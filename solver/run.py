"""Standalone MLE solver. Read a benchmark workspace and emit its submission and handoff."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

from provider import Chat, DEFAULT_MODEL, NEURALDEEP

HERE = Path(__file__).resolve().parent
TABLE_PROMPT = """You are the machine-learning solver. You can propose scikit-learn pipelines;
the local runner trains them and returns development scores. Optimize ROC AUC up or RMSE down.
Only provide JSON, e.g. {"candidates":[{"family":"linear"},{"family":"boosting","depth":4}]}.
Supported families: linear (regularized logistic/ridge), polynomial (numeric expansion + linear),
rbf (approximate kernel + linear), boosting (histogram trees), trees (extra trees).
Optional top_k is a positive integer up to the number of original features: mutual-information selection.
For polynomial you can use degree 2, 3 or 4. For boosting/trees optional depth is 2 through 6.
For linear/polynomial/rbf optional strength is regularization 0.001 to 1000. Omit irrelevant parameters.
Scaling, categorical encoding, imputation and final refitting are automatic. Use up to three
different recipes per round. After receiving validation scores you may reply {"finish":true}.
No other keys are needed. Do not provide prose."""
RESEARCH_PROMPT = """You are the MLE solver conducting experiments. Minimize selection regret plus
absolute forecast error at the target level. Only the listed cheap levels may be probed.
Respond with exactly one JSON object. To probe: {"action":"probe","candidate":"name","level":64,
"hypothesis":"brief experiment purpose"}. To finish: {"action":"finish","candidate":"name",
"predicted_loss":0.02,"conclusion":"brief explanation grounded in the observations"}.
Never repeat a probe. The action after exhausting max_probes must be finish."""


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def user_message(content):
    return {"role": "user", "content": json.dumps(content, ensure_ascii=False, allow_nan=False)}


def propose(chat, messages, deadline):
    for attempt in range(2):
        try:
            return chat.ask(messages, deadline)
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt:
                raise
            messages.append(
                user_message(
                    {
                        "error": f"Invalid JSON reply ({type(exc).__name__}). Return just the requested object."
                    }
                )
            )


PLANNER_ERRORS = (ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired)


def tabular(work, spec, chat, record, deadline):
    from tabular import Table

    table = Table(work, spec)
    messages = [{"role": "system", "content": TABLE_PROMPT}, user_message(table.profile())]
    trials = record["trials"]
    seen = set()
    for round_no in range(1, 3):
        incumbent = any("score" in t for t in trials)
        try:
            proposal = propose(chat, messages, deadline - 5 if incumbent else deadline)
        except PLANNER_ERRORS as exc:
            if not incumbent:
                raise
            record["recovery"] = {"strategy": "best_validated_recipe", "cause": type(exc).__name__}
            break
        if proposal.get("finish") is True and any("score" in t for t in trials):
            break
        candidates = proposal.get("candidates", [])
        results = []
        if not isinstance(candidates, list) or not candidates:
            results.append({"error": "Expected a non-empty candidates array"})
        else:
            for raw in candidates[:3]:
                trial = {"round": round_no, "recipe": raw}
                try:
                    recipe = table.validate(raw)
                    key = json.dumps(recipe, sort_keys=True)
                    if key in seen:
                        raise ValueError("Recipe already evaluated")
                    seen.add(key)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Solver budget exhausted")
                    trial.update(recipe=recipe, score=table.evaluate(recipe))
                except (ValueError, TypeError) as exc:
                    trial["error"] = str(exc)[:220]
                trials.append(trial)
                results.append(trial)
        save(work / "solver_record.json", record)
        messages.extend(
            [
                {"role": "assistant", "content": json.dumps(proposal)},
                user_message({"development": results}),
            ]
        )
    valid = [t for t in trials if "score" in t]
    if not valid:
        raise ValueError("No proposed recipe produced a valid development score")
    best = (max if table.binary else min)(valid, key=lambda t: t["score"])
    table.submit(best["recipe"])
    recipe = best["recipe"]
    save(work / "recipe.json", recipe)
    submission_hash = hashlib.sha256((work / "submission.csv").read_bytes()).hexdigest()
    answer = {"action": "finish", "selected": recipe, "development_score": best["score"]}
    return (
        1,
        answer,
        dict(
            selected=recipe,
            development_score=best["score"],
            submission="submission.csv",
            submission_sha256=submission_hash,
            recipe="recipe.json",
        ),
    )


def research(work, spec, chat, record, deadline):
    public = {k: spec[k] for k in ("candidates", "cheap_levels", "target_level", "loss", "max_probes")}
    messages = [{"role": "system", "content": RESEARCH_PROMPT}, user_message(public)]
    seen = set()

    def finish_from_observations(cause):
        observations = [t["observation"] for t in record["trials"]]
        level = max(obs["level"] for obs in observations)
        best = min((obs for obs in observations if obs["level"] == level), key=lambda obs: obs["loss"])
        record["recovery"] = {"strategy": "lowest_loss_at_highest_observed_level", "cause": cause}
        answer = {"action": "finish", "candidate": best["candidate"], "predicted_loss": best["loss"],
                  "conclusion": f"At observed level {level}, this candidate had the lowest loss. Forecast carries its measured loss forward."}
        return len(seen) + 1, answer, dict(selected=best["candidate"], predicted_loss=best["loss"], probes=len(seen))

    for step in range(1, spec["max_probes"] + 2):
        remaining = spec["max_probes"] - len(seen)
        allowed = [[name, level] for name in spec["candidates"] for level in spec["cheap_levels"]
                   if remaining and (name, level) not in seen]
        messages.append(user_message({"remaining_probes": remaining, "allowed_probes": allowed,
                                      "allowed_actions": ["probe", "finish"] if allowed else ["finish"]}))
        for retry in range(2):
            try:
                a = propose(chat, messages, deadline - 2 if seen else deadline)
            except PLANNER_ERRORS as exc:
                if not seen:
                    raise
                return finish_from_observations(type(exc).__name__)
            name = a.get("candidate")
            if name in spec["candidates"]:
                if a.get("action") == "finish" and str(a.get("conclusion", "")).strip():
                    v = a.get("predicted_loss")
                    if type(v) in (int, float) and math.isfinite(v) and v >= 0:
                        return step, a, dict(selected=name, predicted_loss=v, probes=len(seen))
                if (
                    a.get("action") == "probe"
                    and a.get("level") in spec["cheap_levels"]
                    and (name, a["level"]) not in seen
                    and len(seen) < spec["max_probes"]
                    and str(a.get("hypothesis", "")).strip()
                ):
                    break
            messages.append(
                user_message(
                    {"error": "Invalid action for remaining probe budget or allowed candidates/levels."}
                )
            )
        else:
            if seen:
                return finish_from_observations("invalid_research_action")
            raise ValueError("No valid research action")
        seen.add((name, a["level"]))
        save(work / f"action-{step}.json", a)
        observation = work / f"observation-{step}.json"
        while not observation.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for observation")
            time.sleep(0.025)
        value = json.loads(observation.read_text())
        record["trials"].append({"action": a, "observation": value})
        save(work / "solver_record.json", record)
        messages.extend([{"role": "assistant", "content": json.dumps(a)}, user_message(value)])
    raise ValueError("No final research decision")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, default=Path.cwd())
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument(
        "--chat-command",
        help="Trusted adapter: reads one Chat Completions request on stdin and writes the response on stdout.",
    )
    ap.add_argument("--env-file", type=Path)
    ap.add_argument(
        "--reproduce",
        type=Path,
        help="Refit this saved tabular recipe on the supplied workspace, without a model call.",
    )
    args = ap.parse_args()
    work = args.workspace.resolve()
    spec = json.loads((work / "task.json").read_text())
    if args.reproduce:
        from tabular import Table

        table = Table(work, spec)
        table.submit(table.validate(json.loads(args.reproduce.read_text())))
        return
    if (work / "action-1.json").exists() or (work / "handoff.json").exists():
        raise ValueError("Choose a fresh task workspace for a new solver attempt")
    env_file = args.env_file or HERE.parent / ".env"
    if args.env_file and not env_file.is_file():
        raise ValueError("Requested env file does not exist")
    if env_file.is_file():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False, interpolate=False)
    url = args.base_url or os.getenv("MLE_BASE_URL") or NEURALDEEP
    neural = urlsplit(url).hostname in {"api.neuraldeep.ru", "api.neuraldeep.tech"}
    model = args.model or os.getenv("MLE_MODEL") or (DEFAULT_MODEL if neural else None)
    if not model:
        ap.error("Select --model or MLE_MODEL for this endpoint")
    command = args.chat_command or os.getenv("MLE_CHAT_COMMAND")
    key = os.getenv("MLE_API_KEY") or (os.getenv("NEURALDEEP_API_KEY") if neural else None)
    if neural and not command and not key:
        ap.error("Set NEURALDEEP_API_KEY for NeuralDeep")
    chat = Chat(model, url, key, command, os.getenv("MLE_REASONING_EFFORT"))
    start = time.monotonic()
    deadline = start + spec.get("budget_s", 240)
    source = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (HERE / "run.py", HERE / "provider.py", HERE / "tabular.py")
    }
    record = {
        "model": model,
        "base_url": url,
        "transport": "command" if command else "https",
        "reasoning_effort": chat.effort,
        "source_sha256": source,
        "calls": chat.calls,
        "trials": [],
    }
    try:
        if spec["kind"] == "research":
            step, answer, details = research(work, spec, chat, record, deadline)
        elif spec["kind"] == "tabular":
            step, answer, details = tabular(work, spec, chat, record, deadline)
        else:
            raise ValueError(f"Unsupported task kind: {spec['kind']}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Solver budget exhausted")
        record["elapsed_s"] = time.monotonic() - start
        record["status"] = "ok"
        if "recovery" in record:
            details["recovery"] = record["recovery"]
        save(work / "solver_record.json", record)
        save(
            work / "handoff.json",
            dict(model=model, task_kind=spec["kind"], trace="solver_record.json", **details),
        )
        save(work / f"action-{step}.json", answer)
    except Exception as exc:
        record.update(status="failed", error=type(exc).__name__, elapsed_s=time.monotonic() - start)
        save(work / "solver_record.json", record)
        raise


if __name__ == "__main__":
    main()
