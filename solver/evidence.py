"""Create and check a solver handoff without invoking a model, scorer or generated program."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(valid, label):
    if not valid:
        raise ValueError(f"Inconsistent evidence: {label}")


def environment():
    packages = {}
    for package in ("numpy", "scipy", "scikit-learn", "pandas", "catboost"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "packages": packages}


def files(work, spec, handoff, step):
    names = {"task.json", "solver_record.json", "handoff.json"}
    for i in range(1, step):
        names.update((f"action-{i}.json", f"observation-{i}.json"))
    if spec["kind"] == "tabular":
        names.update(("fit.csv", "dev.csv", "test.csv", "recipe.json", "submission.csv"))
        if "predictions" in handoff.get("card_comparison", {}).get("gain_interval", {}):
            names.add("card_predictions.json")
    for path in (work / "planner_calls").glob("*.json"):
        names.add(path.relative_to(work).as_posix())
    return names


def programs(spec, trials):
    """Export the exact literal programs with scores, including both sides of the card."""
    if spec["kind"] != "code-research" or spec.get("research_profile") == "arc-repair":
        return {}
    from code_research import materialize_program

    sources = {0: spec["baseline_source"]}
    for trial in trials:
        code = materialize_program(trial["action"]["proposal"], sources)
        if code is not None:
            sources[trial["observation"]["trial"]] = code
    measured = {s["index"] for s in trials[-1]["observation"]["development"] if "score" in s}
    return {f"program-{i}.py": sources[i] for i in sorted(measured) if i in sources}


def prepare(work, spec, record, handoff, step, pending):
    """Hash the final action before its atomic publication to the waiting evaluator."""
    names = files(work, spec, handoff, step)
    for name, code in programs(spec, record["trials"]).items():
        (work / name).write_text(code)
        names.add(name)
    hashes = {name: sha(work / name) for name in sorted(names)}
    hashes[f"action-{step}.json"] = sha(pending)
    return {"version": 1, "final_step": step, "files": hashes, "environment": environment(),
            "source_sha256": record["source_sha256"], "planner_requests": sum(
                name.endswith(".request.json") for name in hashes)}


def check_gain(item, direction, method, control):
    require(item["status"] == "measured", "missing pair")
    require((item["method_score"], item["control_score"]) == (method, control), "card scores")
    gain = (method - control) * (1 if direction == "max" else -1)
    require(math.isfinite(gain) and item["gain"] == gain, "card gain")
    require(item["outcome"] == ("better" if gain > 0 else "worse" if gain < 0 else "tie"), "card outcome")


def check_result(work, task, record, result, final):
    kind, trials = task["kind"], record["trials"]
    require(result["task_kind"] == kind and result["model"] == record["model"], "task and model")
    require(record["status"] == "ok" and final["action"] == "finish", "completion")
    require(record.get("recovery") == result.get("recovery"), "recovery")
    card = task.get("idea_card")
    if isinstance(card, dict):
        for field, summary in (("recipe_pair", "card_comparison"), ("candidate_pair", "card_comparison"),
                               ("curve_pair", "curve_comparison")):
            if field in card:
                require(summary in result, "missing " + summary)
        if kind == "code-research" and "ablation" in card:
            require("card_ablation" in result, "missing ablation")
    if "idea_card" in result or any(key in result for key in ("card_comparison", "curve_comparison", "card_ablation")):
        require(task["idea_card"] == result["idea_card"], "card")
        cost = result["execution"]
        require(cost["elapsed_s"] == record["elapsed_s"] and cost["budget_s"] == task.get("budget_s", 240)
                and cost["probes_used"] == len(trials), "cost")
    chosen = result["selected"]
    require(chosen == final["selected" if kind in ("tabular", "code-research") else "candidate"], "selection")
    if kind == "tabular":
        require(read(work / "recipe.json") == chosen, "recipe")
        require(sha(work / "submission.csv") == result["submission_sha256"], "submission")
        require(result["development_score"] == final["development_score"]
                and math.isfinite(result["development_score"]), "selected score")
        scores = {t["id"]: t["score"] for t in trials if "score" in t}
        pair = result.get("card_comparison")
        direction = "max" if task["metric"] == "auc" else "min"
        if pair:
            require(pair == record["card_comparison"], "recorded card")
            for role in ("method", "control"):
                t = trials[pair[role + "_trial"] - 1]
                require(t["source"] == "card_" + role, "recipe role")
            interval = pair.get("gain_interval", {})
            if interval.get("status") == "estimated":
                p = work / "card_predictions.json"
                require(sha(p) == interval["sha256"] and read(p)["dev_sha256"] == sha(work / "dev.csv"),
                        "paired predictions")
    else:
        require(len(trials) <= task["max_probes"], "probe budget")
        for i, t in enumerate(trials, 1):
            require(read(work / f"action-{i}.json") == t["action"], f"trial {i}")
            require(read(work / f"observation-{i}.json") == t["observation"], f"observation {i}")
        if kind == "research":
            require(result["probes"] == len(trials) and result["predicted_loss"] == final["predicted_loss"]
                    and chosen in task["candidates"] and math.isfinite(result["predicted_loss"]),
                    "loss prediction")
            if "curve_comparison" in result:
                data = result["curve_comparison"]
                plan = task["idea_card"]["curve_pair"]
                require(data == record["curve_comparison"] and data["status"] == "measured"
                        and data["direction"] == "min" and data["metric"] == task["loss"], "curve summary")
                require([r["level"] for r in data["levels"]] == plan["levels"], "curve levels")
                for role in ("method", "control"):
                    require(data[role + "_candidate"] == plan[role], "curve role")
                losses = {(o["candidate"], o["level"]): o["loss"] for o in (t["observation"] for t in trials)}
                for row in data["levels"]:
                    check_gain(row, "min", losses[plan["method"], row["level"]], losses[plan["control"], row["level"]])
            return
        direction = task["direction"]
        if kind == "search":
            scores = {o["candidate"]: o["value"] for o in (t["observation"] for t in trials)}
            require(result["probes"] == len(trials) and scores[chosen] == result["development_score"]
                    and task["candidates"][chosen] == result["config"], "configuration")
            if task.get("search_profile") == "robust-hypothesis":
                require(trials[-1]["observation"]["stability"]["recommended"] == chosen, "stability")
            else:
                choose = max if direction == "max" else min
                require(chosen == choose(scores, key=scores.get), "best measured configuration")
            pair = result.get("card_comparison")
            if pair:
                plan = task["idea_card"]["candidate_pair"]
                for role in ("method", "control"):
                    require(plan[role] == pair[role + "_candidate"], "candidate role")
        else:
            last = trials[-1]["observation"]
            scores = {o["index"]: o["score"] for o in last["development"] if "score" in o}
            require(chosen == last["winner"] and result["conclusion"] == final["conclusion"]
                    and result["limitation"] == final["limitation"], "program")
            if "development_summary" in result:
                summary = result["development_summary"]
                require(summary["selected"] == chosen and summary["score"] == scores[chosen]
                        and summary["metric"] == task["metric"] and summary["direction"] == direction
                        and summary["baseline_score"] == scores[0]
                        and summary["failed_trials"] == sum("error" in row for row in last["development"]),
                        "program measurements")
            pair = result.get("card_ablation")
            if pair:
                for role in ("method", "control"):
                    key = role + "_trial"
                    require(pair[key] == record["card_progress"][key], "program role")
    if pair:
        require(pair["metric"] == task["metric"] and pair["direction"] == direction, "metric")
        suffix = "_candidate" if kind == "search" else "_trial"
        method, control = (scores.get(pair[k + suffix]) for k in ("method", "control"))
        if method is None or control is None:
            require(pair["status"] == "unmeasured" and "gain" not in pair, "unmeasured pair")
            require((pair.get("method_score"), pair.get("control_score")) == (method, control), "partial scores")
        else:
            check_gain(pair, direction, method, control)


def recompute_dev(work, task, hand):
    """Re-score paired predictions without fitting or running a generated program."""
    pair = hand.get("card_comparison")
    if task["kind"] != "tabular" or pair is None:
        return {"status": "unavailable", "reason": "no_tabular_pair"}
    if pair.get("status") != "measured":
        return {"status": "unavailable", "reason": "incomplete_pair"}
    interval = pair.get("gain_interval", {})
    if interval.get("status") != "estimated":
        return {"status": "unavailable", "reason": interval.get("reason", "predictions_not_saved")}
    import numpy as np
    from tabular import Table

    table = Table(work, task)
    require(task.get("dev_sampling", "iid") == "iid", "sampling assumption")
    data = read(work / "card_predictions.json")
    require(data["order"] == "dev.csv" and interval["predictions"] == "card_predictions.json", "row order")
    predictions = []
    for role in ("method", "control"):
        pred = np.asarray(data[role], dtype=float)
        require(pred.shape == (len(table.dev),) and np.isfinite(pred).all(), "prediction shape")
        score = table.score(table.dev[table.target], pred)
        require(math.isclose(score, pair[role + "_score"], abs_tol=1e-12, rel_tol=1e-12), role + " dev score")
        predictions.append(pred)
    computed = table.paired_interval(*predictions, remaining_s=math.inf)
    require(computed["status"] == "estimated", "interval availability")
    for key, value in computed.items():
        if key in ("low", "high"):
            require(math.isclose(value, interval[key], abs_tol=1e-12, rel_tol=1e-12), "interval " + key)
        else:
            require(value == interval[key], "interval " + key)
    return {"status": "recomputed", "gain": pair["gain"], "low": computed["low"], "high": computed["high"]}


def verify(work, expected=None, *, check_dev=False):
    """Local integrity check. Only an independently stored manifest digest anchors provenance."""
    manifest = work / "evidence.json"
    if expected:
        require(sha(manifest) == expected, "external digest")
    lock = read(manifest)
    task, rec, hand = (read(work / name) for name in ("task.json", "solver_record.json", "handoff.json"))
    require(lock["version"] == 1 and lock["source_sha256"] == rec["source_sha256"], "source inventory")
    expected_source = {"run.py", "tabular.py", "provider.py", "evidence.py"}
    if task["kind"] == "code-research":
        expected_source.add("code_research.py")
    require(set(lock["source_sha256"]) == expected_source, "source inventory")
    for name, checksum in lock["source_sha256"].items():
        require(sha(HERE / name) == checksum, "source " + name)
    step = 1 if task["kind"] == "tabular" else len(rec["trials"]) + 1
    final = f"action-{step}.json"
    code = programs(task, rec["trials"])
    names = files(work, task, hand, step) | set(code) | {final}
    require(lock["final_step"] == step and names == set(lock["files"]), "file inventory")
    for name in names:
        require(sha(work / name) == lock["files"][name], name)
    for name, text in code.items():
        require((work / name).read_text() == text, name + " ancestry")
    check_result(work, task, rec, hand, read(work / final))
    info = {"status": "verified", "files": len(names), "sha256": sha(manifest),
            "environment_matches": environment() == lock["environment"], "external_digest": bool(expected)}
    if check_dev:
        info["dev_check"] = recompute_dev(work, task, hand)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--sha256", help="Trusted evidence.json digest from the caller")
    parser.add_argument("--recompute-dev", action="store_true", help="Recompute saved tabular pair scores and CI")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.workspace, args.sha256, check_dev=args.recompute_dev)))
    except (OSError, KeyError, TypeError, IndexError, ValueError, ImportError) as exc:
        parser.exit(1, json.dumps({"status": "failed", "error": str(exc)}) + "\n")
