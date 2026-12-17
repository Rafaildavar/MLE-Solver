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
        if handoff["development_predictions"]["status"] == "saved":
            names.add("development.npz")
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


def check_receipts(work, lock, record, result):
    from provider import token_usage

    n = lock["planner_requests"]
    names = {f"planner_calls/{i:04d}.{part}.json" for i in range(1, n + 1) for part in ("request", "result")}
    require(names == {name for name in lock["files"] if name.startswith("planner_calls/")}, "planner journal")
    metadata = []
    for i in range(1, n + 1):
        request = read(work / f"planner_calls/{i:04d}.request.json")
        receipt = read(work / f"planner_calls/{i:04d}.result.json")
        require(request["model"] == record["model"] and receipt.get("status") in ("ok", "error"),
                "planner request")
        if "metadata" in receipt:
            metadata.append(receipt["metadata"])
    require(metadata == record["calls"], "planner accounting")
    require(result["planner_usage"] == record["planner_usage"] == token_usage(metadata, n), "planner usage")


def check_probes(task, trials):
    seen = set()
    for trial in trials:
        a, o = trial["action"], trial["observation"]
        require(a.get("action") == "probe" and a["candidate"] in task["candidates"]
                and o["candidate"] == a["candidate"], "probe candidate")
        value = o["loss"] if task["kind"] == "research" else o["value"]
        require(type(value) in (float, int) and math.isfinite(value), "probe value")
        if task["kind"] == "research":
            require(type(a["level"]) is int and a["level"] == o["level"] and a["level"] in task["cheap_levels"]
                    and a["level"] < task["target_level"], "probe level")
        key = a["candidate"], a.get("level")
        require(key not in seen, "duplicate probe")
        seen.add(key)


def check_search_trace(task, trials, hand, scores):
    from run import search_card_pair, scheduled_candidates
    from planning import factorial_schedule

    pair = search_card_pair(task)
    plan = scheduled_candidates(task, pair) + factorial_schedule(task, pair)
    require(len(trials) >= len(plan), "missing scheduled probes")
    sign = 1 if task["direction"] == "max" else -1
    profile = task.get("search_profile", "direct")
    visited = set()
    winner = None
    for i, t in enumerate(trials):
        a, obs = t["action"], t["observation"]
        cid = a["candidate"]
        if i < len(plan):
            require(cid == plan[i]["candidate"], "scheduled candidate")
        if i and profile != "direct":
            hypothesis = a["hypothesis"]
            parent = hypothesis["parent"]
            require(parent in visited and hypothesis["expected"] in ("better", "worse")
                    and hypothesis["reason"].strip(), "prospective hypothesis")
            if i < len(plan):
                expected = plan[i]
                require(hypothesis == dict(parent=expected.get("parent", plan[i-1]["candidate"]),
                                           expected=expected["expected"], reason=expected["reason"].strip()),
                        "prospective direction")
            gain = sign * (scores[cid] - scores[parent])
            outcome = "better" if gain > 0 else "worse" if gain < 0 else "tie"
            p, q = (task["candidates"][k] for k in (parent, cid))
            changes = sorted(k for k in p.keys() | q.keys() if p.get(k) != q.get(k))
            require(obs["comparison"] == dict(parent=parent, changed=changes, dev_gain=gain,
                                               outcome=outcome, supported=outcome == hypothesis["expected"]),
                    "hypothesis outcome")
        if profile == "robust-hypothesis":
            s, anchor = obs["stability"], task["default"]
            require(s["anchor"] == anchor and (i or cid == anchor), "stability anchor")
            worst = s["worst_omitted_group_gain"]
            eligible = cid == anchor or (worst is not None and worst > 0 and sign * (scores[cid]-scores[anchor]) > 0)
            if eligible and (winner is None or sign * (scores[cid]-scores[winner]) > 0):
                winner = cid
            require(s["eligible"] == eligible and s["recommended"] == winner, "stability eligibility")
        visited.add(cid)
    if profile == "robust-hypothesis":
        require(hand["unfiltered_dev_winner"] == max(scores, key=lambda n: sign*scores[n]), "unfiltered choice")


def check_code_trace(task, trials, hand, scores):
    from code_research import (compare_experiments, materialize_program, normalize_source, prepare_card_control,
                               same_program)
    from program_tools import planned_variants

    last = trials[-1]["observation"]
    choose = max if task["direction"] == "max" else min
    require(all(math.isfinite(x) for x in scores.values()) and scores[0] == task["baseline_score"]
            and last["winner"] == choose(scores, key=scores.get), "development winner")
    require([t["observation"]["trial"] for t in trials] == list(range(1, len(trials)+1)), "trial order")
    inventory = {row["index"]: row for row in last["development"]}
    require(len(inventory) == len(last["development"]) and set(inventory) == set(range(len(trials)+1)),
            "development inventory")
    for i, t in enumerate(trials, 1):
        obs = t["observation"]
        row = inventory[i]
        require(("score" in row) != ("error" in row), "trial outcome")
        if task.get("mode") == "precommit":
            require(obs.get("committed") is True and "score" not in obs and "error" not in obs,
                    "precommit disclosure")
        elif task.get("research_profile") != "arc-repair":
            require(all(obs.get(k) == row.get(k) for k in ("score", "error", "diagnostics")),
                    "trial result disclosure")
    require(hand["experiment_comparisons"] == compare_experiments(trials, last["development"], task["direction"]),
            "experiment comparisons")
    if task.get("research_profile") == "arc-repair":
        return
    code = programs(task, trials)
    require(len(code) == len(scores), "measured source inventory")
    pair = hand.get("card_ablation")
    if not pair:
        return
    m, c = pair["method_trial"], pair["control_trial"]
    if task.get("research_profile") in (None, "adaptive", "slice-hypothesis", "repair-feedback"):
        first = next((i for i,t in enumerate(trials, 1) if "paired_control" in t["action"]["proposal"]), None)
        require(first == m, "first declared method")
    if pair["status"] != "measured":
        return
    source = code[f"program-{m}.py"]
    ctrl = code[f"program-{c}.py"]
    require(not same_program(source, ctrl), "method equals control")
    action = trials[m-1]["action"]["proposal"]
    declared = action["paired_control"]
    if "existing_trial" in declared:
        require(declared == {"existing_trial": c} and c < m, "referenced control")
    else:
        candidate, _ = prepare_card_control(dict(action, source=source), m, 1, {})
        require(candidate is not None, "control plan")
        target = materialize_program(candidate, {m: source})
        if "source" in candidate:
            target, _ = normalize_source(target, task)
        require(same_program(target, ctrl) and (c < m or c == m+1), "declared control program")
    if task.get("research_profile") == "slice-hypothesis" and c > m:
        control = trials[c-1]["action"]["proposal"]
        require(control["parent"] == m and all(declared[k] == control[k] for k in
                                                ("slice", "reason", "mase_direction")), "slice plan")
        result = trials[c-1]["observation"]["slice_result"]
        label = declared["slice"]
        base, actual = [inventory[i]["diagnostics"]["error_slices"][label]["mase"] for i in (m, c)]
        observed = "lower" if actual < base else "higher" if actual > base else "tie"
        require(result == dict(slice=label, parent_mase=base, candidate_mase=actual, observed=observed,
                               matched=observed == declared["mase_direction"]), "slice direction")
        require(hand.get("control_slice") == dict(result, comparison="control_vs_method"), "slice result")
    else:
        require("control_slice" not in hand, "unexpected slice")
    sweep = hand.get("parameter_sweep")
    if "parameter_sweep" in task["idea_card"] and task.get("research_profile") in (None, "adaptive"):
        require(isinstance(sweep, dict), "missing sweep")
    if sweep and "trials" in sweep:
        plan = task["idea_card"]["parameter_sweep"]
        slot = max(c, m) + 1
        expected = planned_variants(plan, source, m, task["max_probes"]-slot+1)
        ids = list(range(slot, slot+len(expected)))
        require(sweep["method_trial"] == m and sweep["values"] == plan["values"]
                and sweep["name"] == plan["name"] and sweep["trials"] == ids
                and sweep["scores"] == [scores.get(i) for i in ids], "sweep measurements")
        require(sweep["status"] == ("measured" if all(i in scores for i in ids) else "incomplete"), "sweep status")
        for i, proposed in zip(ids, expected):
            require(trials[i-1]["action"]["proposal"] == proposed, "sweep intervention")


def check_forecast(task, trials, hand, record):
    from run import recovery_forecast

    observations = [t["observation"] for t in trials]
    require(hand["forecast_basis"] == ("observations" if trials else "prior_only"), "forecast basis")
    calibration = hand.get("forecast_calibration")
    require(calibration == record.get("forecast_calibration"), "calibration metadata")
    if calibration:
        last = max((o for o in observations if o["candidate"] == hand["selected"]), key=lambda o: o["level"])
        ref, method = recovery_forecast(task, observations, last)
        require(calibration["reference"] == ref and calibration["reference_method"] == method
                and calibration["planner_weight"] == .5 and (calibration["planner"] + ref)/2 == hand["predicted_loss"],
                "forecast calibration")
    if "recovery" in hand:
        level = max(o["level"] for o in observations)
        best = min((o for o in observations if o["level"] == level), key=lambda o: o["loss"])
        ref, method = recovery_forecast(task, observations, best)
        require(hand["selected"] == best["candidate"] and hand["predicted_loss"] == ref
                and hand["recovery"]["forecast_method"] == method, "recovery forecast")


def check_result(work, task, record, result, final):
    kind, trials = task["kind"], record["trials"]
    require(result["task_kind"] == kind and result["model"] == record["model"], "task and model")
    require(record["status"] == "ok" and final["action"] == "finish", "completion")
    require(0 <= record["elapsed_s"] <= task.get("budget_s", 240), "elapsed time")
    require(result["trace"] == "solver_record.json" and result["evidence"] == "evidence.json", "handoff paths")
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
        require(result["recipe"] == "recipe.json" and result["submission"] == "submission.csv", "tabular paths")
        archive = result["development_predictions"]
        require([t["id"] for t in trials] == list(range(1, len(trials)+1)), "trial sequence")
        if archive["status"] == "saved":
            require(archive["path"] == "development.npz" and archive["order"] == "dev.csv"
                    and archive["dev_sha256"] == sha(work / "dev.csv")
                    and archive["sha256"] == sha(work / "development.npz")
                    and archive["trial_ids"] == [t["id"] for t in trials if "score" in t], "dev archive")
        else:
            require(archive == {"status": "unavailable", "reason": "prediction_size_limit"}, "missing dev archive")
        require(sha(work / "submission.csv") == result["submission_sha256"], "submission")
        require(result["development_score"] == final["development_score"]
                and math.isfinite(result["development_score"]), "selected score")
        scores = {t["id"]: t["score"] for t in trials if "score" in t}
        require(all(math.isfinite(v) for v in scores.values()), "trial scores")
        measured = [t for t in trials if "score" in t and t["recipe"] == chosen]
        if measured:
            require(measured[0]["score"] == result["development_score"], "selected trial")
        else:
            audit = record["ensemble_selection"]
            require(chosen["family"] == "blend" and chosen["members"] ==
                    [trials[audit[k]-1]["recipe"] for k in ("single_id", "partner_id")], "blend members")
            require(any(c["decision"] == "eligible" and c["partner_id"] == audit["partner_id"]
                        and c["weight"] == chosen.get("weight", .5) and c["dev_score"] == result["development_score"]
                        for c in audit["comparisons"]), "blend score")
        pair = result.get("card_comparison")
        direction = "max" if task["metric"] == "auc" else "min"
        if pair:
            require(pair == record["card_comparison"], "recorded card")
            for role in ("method", "control"):
                t = trials[pair[role + "_trial"] - 1]
                require(t["source"] == "card_" + role and t["recipe"] == card["recipe_pair"][role], "recipe role")
            interval = pair.get("gain_interval", {})
            if interval.get("status") == "estimated":
                p = work / "card_predictions.json"
                require(sha(p) == interval["sha256"] and read(p)["dev_sha256"] == sha(work / "dev.csv"),
                        "paired predictions")
    else:
        require(len(trials) <= task["max_probes"], "probe budget")
        if kind in ("research", "search"):
            check_probes(task, trials)
        for i, t in enumerate(trials, 1):
            require(read(work / f"action-{i}.json") == t["action"], f"trial {i}")
            require(read(work / f"observation-{i}.json") == t["observation"], f"observation {i}")
        if kind == "research":
            from planning import grounded_forecast
            check_forecast(task, trials, result, record)
            seen = {(t["observation"]["candidate"], t["observation"]["level"]) for t in trials}
            require(grounded_forecast(task, seen, chosen, result["predicted_loss"]), "forecast basis")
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
            check_search_trace(task, trials, result, scores)
            require(result["probes"] == len(trials) and scores[chosen] == result["development_score"]
                    and task["candidates"][chosen] == result["config"], "configuration")
            if task.get("search_profile") == "robust-hypothesis":
                require(trials[-1]["observation"]["stability"]["recommended"] == chosen, "stability")
            else:
                choose = max if direction == "max" else min
                require(chosen == choose(scores, key=scores.get), "best measured configuration")
            pair = result.get("card_comparison")
            if "factorial" in (card or {}):
                from planning import factorial_effect, factorial_schedule
                factorial_schedule(task, card["candidate_pair"])
                require(result.get("factorial_comparison") == factorial_effect(task, scores), "factorial effects")
            if pair:
                plan = task["idea_card"]["candidate_pair"]
                for role in ("method", "control"):
                    require(plan[role] == pair[role + "_candidate"], "candidate role")
        else:
            last = trials[-1]["observation"]
            scores = {o["index"]: o["score"] for o in last["development"] if "score" in o}
            check_code_trace(task, trials, result, scores)
            if "parameter_sweep" in record or "parameter_sweep" in result:
                require(all(result["parameter_sweep"][key] == value for key, value in
                            record["parameter_sweep"].items()), "sweep journal")
            require(chosen == last["winner"] and result["conclusion"] == final["conclusion"]
                    and result["limitation"] == final["limitation"], "program")
            require("development_summary" in result, "development summary")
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
        require(pair["metric"] == task["metric"] and pair["direction"] == direction
                and pair["split"] == "development", "metric")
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
    expected_source = {"run.py", "tabular.py", "provider.py", "evidence.py", "recipes.py",
                       "planning.py", "sampling.py", "validation.py", "progress.py"}
    if task["kind"] == "code-research":
        expected_source.update(("code_research.py", "program_tools.py"))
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
    check_receipts(work, lock, rec, hand)
    check_result(work, task, rec, hand, read(work / final))
    info = {"status": "verified", "files": len(names), "sha256": sha(manifest),
            "environment_matches": environment() == lock["environment"], "external_digest": bool(expected)}
    if check_dev:
        info["dev_check"] = recompute_dev(work, task, hand)
        if task["kind"] == "tabular":
            from tabular import Table
            from validation import rescore
            info["all_dev"] = rescore(Table(work, task), rec, hand)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--sha256", help="Trusted evidence.json digest from the caller")
    parser.add_argument("--recompute-dev", action="store_true", help="Re-score tabular trials, choice and pair interval")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.workspace, args.sha256, check_dev=args.recompute_dev)))
    except (OSError, KeyError, TypeError, IndexError, ValueError, ImportError) as exc:
        parser.exit(1, json.dumps({"status": "failed", "error": str(exc)}) + "\n")
