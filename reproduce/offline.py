"""Replay a synthetic v5.1 experiment with the archived planner configuration."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(HERE / "scorer"))

import pandas as pd
import generators
import solver_study
from tasks import Tabular, sha
from trace_corpus import read, write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(output, arm):
    """The control is read locally from this project's Git history. No network."""
    entry = read(HERE / "sources.json")[arm]
    dest = output / "sources" / arm
    dest.mkdir(parents=True)
    for name, digest in entry["modules"].items():
        require(Path(name).name == name and name.endswith(".py"), "Invalid module name")
        if arm == "base":
            raw = subprocess.check_output(
                ["git", "show", entry["commit"] + ":solver/" + name], cwd=ROOT
            )
        else:
            raw = (ROOT / "solver" / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"Source mismatch for {arm}/{name}")
        (dest / name).write_bytes(raw)
    return dest / "run.py"


def prepare(output, name, reference):
    """Generate data, hold labels outside the workspace and check the archive digest."""
    case = output / "inputs" / name
    case.mkdir(parents=True)
    seed = reference["seed"]
    if name.startswith("Q"):
        parts, binary, extra = generators.synthetic(int(name[1]), seed)
        fit, dev, test = parts
        task = dict(kind="tabular", seed=seed, metric="auc" if binary else "rmse",
                    target="target", id="id", rows=list(map(len, parts)), budget_s=60,
                    instruction="Minimize RMSE or maximize AUC.", **extra)
    else:
        task = reference["task"]
        fit, dev, test = generators.data(seed, task["metric"] == "auc", name.startswith("E2"))
        if name == "E1-shared":
            test.loc[test.index[0], "site"] = dev.site.iloc[0]
        if name == "E1-missing":
            dev["site"] = dev["site"].astype(float)
            dev.loc[dev.index[0], "site"] = float("nan")
        if name == "E1-small":
            dev = dev.iloc[:70].copy()
        if name == "E2-overlap":
            test.loc[test.index[0], "when"] = dev.when.iloc[-1]
        if name == "E2-order":
            fit = fit.iloc[::-1].copy()
    labels = output / "references" / (name + ".csv")
    labels.parent.mkdir(exist_ok=True)
    test.set_index("id")["target"].to_csv(labels)
    fit.to_csv(case / "fit.csv", index=False)
    dev.to_csv(case / "dev.csv", index=False)
    test.drop(columns=["target"]).to_csv(case / "test.csv", index=False)
    files = [case / n for n in ("fit.csv", "dev.csv", "test.csv")] + [labels]
    revision = hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest()
    require(revision == reference["data_revision"], f"{name} data differ. Check the pinned environment.")
    write(case / "task.json", task)
    write(case / "scoring.json", dict(labels_sha256=sha(labels), data_revision=revision))
    shutil.copyfile(HERE / "fixtures" / (reference["fixture"] + ".json"), case / "fixture.json")
    return case, labels


def compare_recipe(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(compare_recipe(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(compare_recipe(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, float):
        return math.isclose(actual, expected, abs_tol=1e-7, rel_tol=1e-7)
    return actual == expected


def grade_pair(episode, labels, solver, spec, handoff, expected):
    """Refit both declared recipes after selection. Never substitute the winner."""
    task = Tabular.__new__(Tabular)
    task.spec, task.name = spec, spec["metric"]
    task.reference = pd.read_csv(labels).set_index("id")["target"]
    pair = handoff["card_comparison"]
    require(pair["status"] == "measured", "Missing development measurement")
    scores = {}
    for role in ("control", "method"):
        recipe = spec["idea_card"]["recipe_pair"][role]
        workspace = episode / role
        workspace.mkdir()
        for filename in solver_study.INPUTS:
            shutil.copyfile(episode / "workspace" / filename, workspace / filename)
        write(workspace / "recipe.json", recipe)
        start = time.monotonic()
        subprocess.run([sys.executable, str(solver), "--workspace", str(workspace),
                        "--reproduce", str(workspace / "recipe.json")],
                       check=True, timeout=spec["budget_s"], env=solver_study.runtime(episode))
        elapsed = time.monotonic() - start
        result = task.score(workspace, dict(action="finish", selected=recipe))
        write(episode / ("pair-" + role + ".json"),
              dict(role=role, recipe=recipe, elapsed_s=elapsed, scores=result, split="holdout"))
        scores[role] = result[task.name]
        require(math.isclose(scores[role], expected[role], abs_tol=1e-6), f"{role} score differs")
    direction = 1 if task.name == "auc" else -1
    scores["gain"] = direction * (scores["method"] - scores["control"])
    return scores


def check(episode, case, labels, solver, expected, arm, strict):
    status = solver_study.run(case, solver, episode)
    result = solver_study.grade(case, solver, episode, labels)
    require(status == result["status"] == expected["status"], f"{status}. Inspect {episode}/solver.log")
    work = episode / "workspace"
    values = {"status": status, "elapsed_s": result["elapsed_s"]}
    if status != "ok":
        require(expected["error"] in (episode / "solver.log").read_text(), "Unexpected failure")
        require(not list((work / "planner_calls").glob("*.request.json"))
                and not (work / "submission.csv").exists()
                and not read(work / "solver_record.json")["trials"], "Failure occurred too late")
        values["expected_rejection"] = expected["error"]
        return values
    spec, hand = read(work / "task.json"), read(work / "handoff.json")
    require(result["reproduced"], "Replaying the selected recipe changed predictions")
    require(compare_recipe(hand["selected"], expected["selected"]), "Different selected recipe")
    score = result["scores"][spec["metric"]]
    require(math.isclose(score, expected["holdout"], abs_tol=1e-6), "Different holdout score")
    identical = result["scores"]["sha256"] == expected["submission_sha256"]
    require(not strict or identical, "Prediction bytes differ from the original run")
    values.update(metric=spec["metric"], selected=hand["selected"], score=score,
                  replay_identical=True, archive_identical=identical)
    if arm == "final":
        digest = read(episode / "seal.json")["workspace_sha256"]["evidence.json"]
        verification = subprocess.check_output([sys.executable, str(solver.parent / "evidence.py"),
                                                str(work), "--sha256", digest, "--recompute-dev"])
        write(episode / "verification.json", json.loads(verification))
    if "method" in expected:
        values["pair"] = grade_pair(episode, labels, solver, spec, hand, expected)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", nargs="+", help="One or more IDs, e.g. E1-rmse Q1-15101")
    mode.add_argument("--suite", choices=["quality", "partitions", "all"])
    parser.add_argument("--compare", action="store_true", help="Also run the v4.1 control from Git")
    parser.add_argument("--strict", action="store_true", help="Require original prediction bytes")
    parser.add_argument("--out", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    expected = read(HERE / "expected.json")
    if args.suite:
        prefix = {"quality": "Q", "partitions": "E", "all": ""}[args.suite]
        names = [name for name in expected if name.startswith(prefix)]
    else:
        names = args.case or ["E1-rmse"]
    if set(names) - expected.keys() or len(set(names)) != len(names):
        parser.error("Choose distinct case IDs from reproduce/expected.json")
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.out or ROOT / "harness" / "runs" / version).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output}", flush=True)
    arms = ["base", "final"] if args.compare else ["final"]
    solvers = {arm: sources(output, arm) for arm in arms}
    results = []
    for name in names:
        ref = expected[name]
        case, labels = prepare(output, name, ref)
        for arm, solver in solvers.items():
            episode = output / arm / name
            start = time.monotonic()
            row = dict(name=name, arm=arm, valid_input=ref["valid"])
            try:
                row.update(check(episode, case, labels, solver, ref[arm], arm, args.strict))
                row["matched"] = True
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
                row.update(matched=False, error=str(err))
            row["wall_s"] = time.monotonic() - start
            results.append(row)
            write(output / "checks.json", results)
            print(json.dumps(row), flush=True)
    passed = sum(r["matched"] for r in results)
    print(f"Matched {passed}/{len(results)} archived outcomes")
    return int(passed != len(results))


if __name__ == "__main__":
    sys.exit(main())
