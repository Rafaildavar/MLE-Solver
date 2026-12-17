"""Print a verified development-only brief. Never run model proposals or read grader outputs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence


def auc_interval_caveat(pair):
    """Warn when resampling observed rows cannot vary an endpoint AUC."""
    if (pair.get("metric") != "auc" or pair.get("status") != "measured"
            or pair.get("gain_interval", {}).get("status") != "estimated"):
        return None
    boundary = [role for role in ("method", "control") if pair[role + "_score"] in (0.0, 1.0)]
    if not boundary:
        return None
    return {
        "type": "interval_caution", "reason": "auc_at_boundary", "roles": boundary,
        "detail": ("Resampling these dev rows cannot vary the endpoint AUC. "
                   "The paired bootstrap interval can understate uncertainty. "
                   "Check an independent sample before claiming a small effect."),
        "source": "handoff.json",
    }


def summarize(work, expected=None, *, check_dev=False):
    """Describe the submitted choice and the prespecified comparison separately."""
    if not (work / "handoff.json").is_file() and (work / "partial_handoff.json").is_file():
        raise ValueError("Interrupted run. Inspect partial_handoff.json. No complete result exists.")
    verification = evidence.verify(work, expected, check_dev=check_dev)
    task, record, hand, lock = [evidence.read(work / filename) for filename in
                                ("task.json", "solver_record.json", "handoff.json", "evidence.json")]
    kind = task["kind"]
    card = task.get("idea_card") or {}
    trials = record["trials"]
    chosen = hand["selected"]
    dev = hand.get("development_summary", {})
    faults, links = [], {"question": "task.json", "result": "handoff.json", "trials": "solver_record.json"}
    pair = next((hand[k] for k in ("card_comparison", "curve_comparison", "card_ablation") if k in hand), None)
    if kind == "tabular":
        failed = [t["id"] for t in trials if "error" in t]
        links.update(selected="recipe.json", predictions="submission.csv")
        archive = hand.get("development_predictions", {})
        if archive.get("status") == "saved":
            links["development_predictions"] = archive["path"]
    elif kind == "code-research":
        failed = [r["index"] for r in trials[-1]["observation"]["development"] if "error" in r]
        if f"program-{chosen}.py" in lock["files"]:
            links["selected"] = f"program-{chosen}.py"
        links["measurements"] = f"observation-{len(trials)}.json"
    else:
        failed = []
        links["measurements"] = [f"observation-{n}.json" for n in range(1, len(trials) + 1)]
    if failed:
        faults.append({"type": "failed_trials", "ids": failed, "source": "solver_record.json"})
    if "recovery" in hand:
        faults.append({"type": "recovery", "cause": hand["recovery"].get("cause"),
                       "strategy": hand["recovery"]["strategy"], "source": "handoff.json"})
    if "skipped_local" in record:
        faults.append({"type": "skipped_candidates", "details": record["skipped_local"],
                       "source": "solver_record.json"})

    selection = {"value": chosen}
    if kind == "research":
        selection["target_forecast"] = {"predicted_loss": hand["predicted_loss"],
                                        "level": task["target_level"], "measured": False}
    else:
        selection["development_score"] = hand.get("development_score", dev.get("score"))
    if pair:
        roles = {}
        if kind == "tabular":
            from tabular import Table
            key = Table.recipe_key
        else:
            key = lambda value: value
        for role in ("method", "control"):
            if kind == "tabular":
                ref = trials[pair[role + "_trial"] - 1]["recipe"]
            elif kind == "code-research":
                ref = pair.get(role + "_trial")
                if ref is not None and f"program-{ref}.py" in lock["files"]:
                    links[role] = f"program-{ref}.py"
            else:
                ref = pair[role + "_candidate"]
            roles[role] = ref
        selection["role"] = next((k for k, v in roles.items() if v is not None and key(v) == key(chosen)), "other")
        if pair["status"] != "measured":
            missing = [k for k in roles if k + "_score" not in pair]
            faults.append({"type": "incomplete_pair", "missing": missing,
                           "reason": pair.get("reason", "missing_measurement"), "source": "handoff.json"})
        interval = pair.get("gain_interval", {})
        if interval.get("status") == "unavailable":
            faults.append({"type": "interval_unavailable", "reason": interval["reason"], "source": "handoff.json"})
        if interval.get("predictions"):
            links["paired_predictions"] = interval["predictions"]
        if kind == "tabular":
            caveat = auc_interval_caveat(pair)
            if caveat:
                faults.append(caveat)
            if interval.get("conservative", {}).get("sparse_errors"):
                faults.append({"type": "interval_caution", "reason": "rare_ranking_errors",
                               "detail": "Few independent ranking errors. Inspect the conservative bounds too.",
                               "source": "handoff.json"})
    brief = {
        "scope": "development", "kind": kind, "model": hand["model"],
        "question": card.get("research_question"), "method": card.get("method"), "card_id": card.get("id"),
        "metric": task.get("metric", task.get("loss")), "selection": selection,
        "pair": pair, "issues": faults, "evidence": links, "verification": verification,
        "cost": {"elapsed_s": record["elapsed_s"], "budget_s": task.get("budget_s", 240),
                 "trials": len(trials), "planner_requests": lock["planner_requests"]},
    }
    if pair:
        brief["tested"] = roles
    for key in ("factorial_comparison", "parameter_sweep", "control_slice", "forecast_basis"):
        if key in hand:
            brief[key] = hand[key]
    if "dev_fitting" in record:
        brief["cost"]["dev_fitting"] = record["dev_fitting"]
    if "planner_usage" in hand:
        brief["cost"]["usage"] = hand["planner_usage"]
    return brief


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--sha256", help="Independently retained evidence.json digest")
    parser.add_argument("--recompute-dev", action="store_true", help="Re-score tabular trials, choice and pair interval")
    args = parser.parse_args()
    try:
        result = summarize(args.workspace, args.sha256, check_dev=args.recompute_dev)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, KeyError, TypeError, IndexError, ValueError, ImportError) as exc:
        parser.exit(1, json.dumps({"status": "failed", "error": str(exc)}) + "\n")


if __name__ == "__main__":
    main()
