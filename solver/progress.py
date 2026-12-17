"""An atomic observation checkpoint is never a final submission or a holdout result."""
import hashlib
import json
import math
from pathlib import Path


def _delta(row, direction):
    if "method_score" not in row or "control_score" not in row:
        row.update(status="unmeasured", reason="run_interrupted",
                   missing=[role for role in ("control", "method") if role + "_score" not in row])
        return
    gain = (row["method_score"] - row["control_score"]) * (1 if direction == "max" else -1)
    row.update(status="measured", gain=gain, outcome="better" if gain > 0 else "worse" if gain < 0 else "tie")


def _measurements(trials, key):
    scores = {}
    for trial in trials:
        action, obs = trial["action"], trial["observation"]
        if not isinstance(obs, dict):
            continue
        value = obs.get(key)
        if (type(value) in (float, int) and math.isfinite(value) and action.get("candidate") == obs.get("candidate")
                and action.get("level") == obs.get("level")):
            scores[action["candidate"], action.get("level")] = value
    return scores


def make(spec, record, *, interrupted=False):
    """Describe only actually disclosed observations. A failed trial is not a measured loss."""
    kind, card, trials = spec["kind"], spec["idea_card"], record["trials"]
    data = {"status": "interrupted" if interrupted else "checkpoint", "task_kind": kind,
            "model": record.get("model"), "idea_card": card,
            "trace": "solver_record.json" if interrupted else "checkpoint.json",
            "execution": {"budget_s": spec.get("budget_s", 240), "probes_observed": len(trials)}}
    if interrupted:
        data.update(error=record["error"], planner_usage=record.get("planner_usage"))
        data["execution"]["elapsed_s"] = record["elapsed_s"]
    if kind == "code-research" and "ablation" in card:
        from code_research import interrupted_card_result
        data["card_ablation"] = interrupted_card_result(spec, record)
    if kind in ("tabular", "search") and ("recipe_pair" in card or "candidate_pair" in card):
        tab = kind == "tabular"
        direction = ("max" if spec["metric"] == "auc" else "min") if tab else spec["direction"]
        row = dict(metric=spec["metric"], direction=direction, split="development")
        if tab:
            for role in ("control", "method"):
                t = next((t for t in trials if t.get("source") == "card_" + role), None)
                if t is not None:
                    row[role + "_trial"] = t["id"]
                    for key in ("score", "error"):
                        if key in t:
                            row[role + "_" + key] = t[key]
        elif isinstance(card.get("candidate_pair"), dict):
            scores = _measurements(trials, "value")
            for role in ("control", "method"):
                name = card["candidate_pair"].get(role)
                if isinstance(name, str):
                    row[role + "_candidate"] = name
                    if (name, None) in scores:
                        row[role + "_score"] = scores[name, None]
        _delta(row, direction)
        data["card_comparison"] = row
    if kind == "research" and isinstance(card.get("curve_pair"), dict):
        plan = card["curve_pair"]
        scores = _measurements(trials, "loss")
        rows = []
        levels = plan.get("levels")
        for level in levels if isinstance(levels, list) else []:
            if type(level) is not int:
                continue
            row = {"level": level}
            for role in ("control", "method"):
                name = plan.get(role)
                if isinstance(name, str) and (name, level) in scores:
                    row[role + "_score"] = scores[name, level]
            _delta(row, "min")
            rows.append(row)
        complete = rows and all(r["status"] == "measured" for r in rows)
        data["curve_comparison"] = dict(metric=spec["loss"], split="development", direction="min",
                                        status="measured" if complete else "unmeasured", levels=rows,
                                        method_candidate=plan.get("method"), control_candidate=plan.get("control"))
    return data


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(work, spec, record):
    if work is None or not isinstance(spec.get("idea_card"), dict) or not (work / "task.json").is_file():
        return
    data = make(spec, record)
    data["task_sha256"] = _sha(work / "task.json")
    data["trials"] = record["trials"]
    temp = work / "checkpoint.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(work / "checkpoint.json")


def inspect(work):
    """Read either a graceful interruption or the last completed update after process loss."""
    def read(path):
        return json.loads(path.read_text())
    if (work / "handoff.json").exists() or (work / "evidence.json").exists():
        raise ValueError("A published or pending result exists. Check the final handoff.")
    spec = read(work / "task.json")
    partial = work / "partial_handoff.json"
    if partial.is_file():
        result = read(partial)
        record = read(work / "solver_record.json")
        if record.get("status") != "failed" or result != make(spec, record, interrupted=True):
            raise ValueError("Inconsistent interrupted result")
        trials = record["trials"]
    else:
        saved = read(work / "checkpoint.json")
        trials = saved["trials"]
        record = {"model": saved["model"], "trials": trials, "card_progress": saved.get("card_progress", {})}
        if spec["kind"] == "code-research":
            ref = saved.get("card_ablation", {})
            record["card_progress"] = {k: ref.get(k) for k in ("method_trial", "control_trial", "reason")}
        result = make(spec, record)
        if (saved["task_sha256"] != _sha(work / "task.json")
                or saved != dict(result, trials=trials, task_sha256=saved["task_sha256"])):
            raise ValueError("Inconsistent checkpoint")
    if spec["kind"] != "tabular":
        for i, t in enumerate(trials, 1):
            if read(work / f"action-{i}.json") != t["action"] or read(work / f"observation-{i}.json") != t["observation"]:
                raise ValueError("Checkpoint does not match the observed actions")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    try:
        print(json.dumps(inspect(parser.parse_args().workspace), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, str(exc) + "\n")
