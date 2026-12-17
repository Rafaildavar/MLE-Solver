"""Run a tabular solver snapshot, seal its evidence, and grade a frozen episode."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import pandas as pd
from benchmark import verify_tabular_handoff
from tasks import Tabular, sha
from trace_corpus import read, write

ADAPTER = Path(__file__).resolve().parent / "evaluation/replay.py"
INPUTS = ("task.json", "fit.csv", "dev.csv", "test.csv")


def filesums(root, paths):
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths) if p.is_file()}


def runtime(case):
    env = dict(os.environ, MLE_CHAT_COMMAND=shlex.join([sys.executable, str(ADAPTER)]),
               MLE_REPLAY_FIXTURE=str((case / "fixture.json").resolve()), MLE_REASONING_EFFORT="",
               MLE_BASE_URL="http://127.0.0.1:1/v1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("MLE_API_KEY", "NEURALDEEP_API_KEY"):
        env.pop(key, None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    return env


def run(case, solver, episode):
    work = episode / "workspace"
    work.mkdir(parents=True, exist_ok=False)
    for name in INPUTS:
        shutil.copyfile(case / name, work / name)
    spec = read(work / "task.json")
    model = read(case / "fixture.json")["model"]
    cmd = [sys.executable, str(solver.resolve()), "--model", model, "--workspace", str(work.resolve())]
    start = time.monotonic()
    error = None
    with (episode / "solver.log").open("w") as log:
        try:
            proc = subprocess.run(cmd, cwd=work, env=runtime(case), stdout=log, stderr=subprocess.STDOUT,
                                  timeout=spec["budget_s"])
            status = "ok" if proc.returncode == 0 else "error"
            if proc.returncode:
                error = f"Solver exited with code {proc.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
            error = f"Solver exceeded {spec['budget_s']} seconds"
    elapsed = time.monotonic() - start
    if status == "ok":
        try:
            verify_tabular_handoff(work, read(work / "action-1.json"), model)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            status, error = "handoff_error", str(exc)
    receipt = {"status": status, "elapsed_s": elapsed, "model": model, "budget_s": spec["budget_s"],
               "case_sha256": filesums(case, [case / n for n in (*INPUTS, "fixture.json", "scoring.json")]),
               "solver_sha256": filesums(solver.parent, solver.parent.glob("*.py")),
               "workspace_sha256": filesums(work, work.rglob("*")), "solver_log_sha256": sha(episode / "solver.log")}
    if error is not None:
        receipt["error"] = error
    write(episode / "seal.json", receipt)
    return status


def grade(case, solver, episode, labels):
    work = episode / "workspace"
    lock = read(episode / "seal.json")
    if filesums(work, work.rglob("*")) != lock["workspace_sha256"] or sha(episode / "solver.log") != lock["solver_log_sha256"]:
        raise ValueError(f"Frozen episode changed: {episode}")
    if filesums(case, [case / n for n in (*INPUTS, "fixture.json", "scoring.json")]) != lock["case_sha256"]:
        raise ValueError("Grading case differs from inference")
    if filesums(solver.parent, solver.parent.glob("*.py")) != lock["solver_sha256"]:
        raise ValueError("Solver source differs from inference")
    if sha(labels) != read(case / "scoring.json")["labels_sha256"]:
        raise ValueError("Reference labels differ from the frozen case")
    result = {"status": lock["status"], "elapsed_s": lock["elapsed_s"], "labels_sha256": sha(labels)}
    if "error" in lock:
        result["error"] = lock["error"]
    if lock["status"] == "ok":
        spec = read(work / "task.json")
        # Use the same ID, probability and metric checks as the standard scorer.
        task = Tabular.__new__(Tabular)
        task.spec, task.name = spec, spec["metric"]
        task.reference = pd.read_csv(labels).set_index(spec["id"])[spec["target"]]
        try:
            result["scores"] = task.score(work, read(work / "action-1.json"))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result.update(status="scoring_error", error=str(exc))
            write(episode / "scorer_output.json", result)
            return result
        replay = episode / "reproduction"
        replay.mkdir(exist_ok=True)
        for name in INPUTS:
            shutil.copyfile(work / name, replay / name)
        cmd = [sys.executable, str(solver.resolve()), "--workspace", str(replay.resolve()),
               "--reproduce", str((work / "recipe.json").resolve())]
        try:
            with (replay / "reproduce.log").open("w") as log:
                subprocess.run(cmd, env=runtime(case), check=True, stdout=log, stderr=subprocess.STDOUT,
                               timeout=spec["budget_s"])
            result["reproduced"] = sha(replay / "submission.csv") == result["scores"]["sha256"]
            if not result["reproduced"]:
                result.update(status="reproduction_error", error="Prediction file changed on replay")
        except (subprocess.SubprocessError, OSError) as exc:
            result.update(status="reproduction_error", error=str(exc), reproduced=False)
    write(episode / "scorer_output.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "grade"))
    for name in ("case", "solver", "episode"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.action == "grade":
        if args.labels is None:
            parser.error("--labels is required for grading")
        result = grade(args.case, args.solver, args.episode, args.labels)
        print(json.dumps(result))
        sys.exit(result["status"] != "ok")
    else:
        status = run(args.case, args.solver, args.episode)
        print(status)
        sys.exit(status != "ok")
