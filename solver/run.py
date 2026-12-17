"""Standalone MLE solver. Read a benchmark workspace and emit its submission and handoff."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

from provider import Chat, DEFAULT_MODEL, NEURALDEEP, token_usage
from planning import diverse_candidate, factorial_schedule, factorial_effect, grounded_forecast
import progress

HERE = Path(__file__).resolve().parent
TABLE_PROMPT = """You are the machine-learning solver. You can propose scikit-learn pipelines;
the local runner trains them and returns development scores. Optimize ROC AUC up or RMSE down.
Only provide JSON, e.g. {"candidates":[{"family":"linear"},{"family":"boosting","depth":4}]}.
Supported families: linear (regularized logistic/ridge), polynomial (numeric expansion + linear),
rbf (approximate kernel + linear), boosting (histogram trees), trees (extra trees).
sparse_poly (numeric regression, L1 degree four) takes no parameters.
catboost (optional native categorical boosting) requires categorical columns and takes no parameters.
linear_missing adds numeric missingness indicators when fit has missing values. No parameters.
linear_wide is a memory-limited logistic reference for repeated categories with over 24 levels. No parameters.
Optional parameter-free numeric regressors: additive_spline, log_mean (positive targets), sparse_linear
(IID only), huber. Numeric AUC: gaussian_nb, sparse_pairs. Regression with repeated categories: impact
(cross-fitted, IID only), category_ridge (sparse one-hot). calendar needs a declared temporal date.
seasonal_damped needs an explicit period_rows and regular timestamps. All are subject to dimension limits.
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


def refinement_evidence(parent, trial, binary):
    """Attribute a dev difference only when one effective setting changed within a family."""
    before, after = parent["recipe"], trial["recipe"]
    if before["family"] != after["family"] or before["family"] == "blend":
        return None
    defaults = {"strength": 1.0, "degree": 2, "depth": 4 if before["family"] == "boosting" else None}
    changed = [k for k in before.keys() | after.keys()
               if before.get(k, defaults.get(k)) != after.get(k, defaults.get(k))]
    if len(changed) != 1:
        return None
    k = changed[0]
    return {"parent_id": parent["id"], "parameter": k,
            "before": before.get(k, defaults.get(k)), "after": after.get(k, defaults.get(k)),
            "dev_gain": (trial["score"] - parent["score"]) * (1 if binary else -1)}


def refit_validated(table, recipe, score, trials, record, deadline):
    ranked = sorted(trials, key=lambda trial: trial["score"], reverse=table.binary)
    alternatives = [(trial["recipe"], trial["score"]) for trial in ranked if trial["recipe"] != recipe]
    audit = record["ensemble_selection"]
    for candidate, dev_score in [(recipe, score), *alternatives]:
        if time.monotonic() >= deadline:
            raise TimeoutError("Solver budget exhausted before refit")
        try:
            table.submit(candidate)
        except (ValueError, TypeError) as exc:
            failure = {"recipe": candidate, "cause": type(exc).__name__, "detail": str(exc)[:220]}
            audit.setdefault("refit_failures", []).append(failure)
            if candidate["family"] == "blend":
                audit["refit_fallback"] = failure["cause"]
            continue
        if "refit_failures" in audit:
            recovery = {"strategy": "next_validated_recipe_after_refit",
                        "cause": audit["refit_failures"][0]["cause"]}
            if "recovery" in record:
                recovery["previous"] = record["recovery"]
            record["recovery"] = recovery
        return candidate, dev_score
    raise ValueError(f"No validated recipe could be refitted: {audit['refit_failures'][-1]['detail']}")


def recipe_pair(card, table):
    if not isinstance(card, dict) or "recipe_pair" not in card:
        return None
    if not all(isinstance(card.get(k), str) and card[k].strip() for k in ("research_question", "method")):
        raise ValueError("A recipe card requires research_question and method")
    pair = card["recipe_pair"]
    if not isinstance(pair, dict) or set(pair) != {"method", "control"}:
        raise ValueError("A recipe_pair requires method and control recipes")
    recipes = {role: table.validate(pair[role]) for role in ("control", "method")}
    for recipe in recipes.values():
        if recipe["family"] == "blend":
            left, right = recipe["members"]
            if table.recipe_key(left) == table.recipe_key(right):
                raise ValueError("A card blend requires two distinct members")
    if table.recipe_key(recipes["control"]) == table.recipe_key(recipes["method"]):
        raise ValueError("The method and control must have different effective recipes")
    return recipes


def tabular(work, spec, chat, record, deadline):
    from tabular import Table
    from validation import DevelopmentFits, save_predictions

    table = Table(work, spec)
    fits = DevelopmentFits(table)
    messages = [{"role": "system", "content": TABLE_PROMPT}, user_message(table.profile())]
    trials = record["trials"]
    seen = {}
    predictions = {}
    leader = None

    def evaluate(raw, round_no, *, card_recipe=False):
        trial = {"id": len(trials) + 1, "round": round_no, "recipe": raw}
        try:
            recipe = table.validate(raw) if card_recipe else table.validate_candidate(raw)
            key = table.recipe_key(recipe)
            if key in seen:
                trial["duplicate_of"] = seen[key]
                raise ValueError("Recipe already evaluated")
            seen[key] = trial["id"]
            started = time.monotonic()
            if started >= deadline:
                raise TimeoutError("Solver budget exhausted")
            pred, full_cost = fits.predict(recipe)
            score = table.score(table.dev[table.target], pred)
            elapsed = time.monotonic() - started
            trial.update(recipe=recipe, score=score, fit_s=max(full_cost, elapsed), validation_s=elapsed)
            predictions[trial["id"]] = pred
            if leader is not None:
                evidence = refinement_evidence(leader, trial, table.binary)
                if evidence:
                    trial["comparison"] = evidence
        except (ValueError, TypeError) as exc:
            trial["error"] = str(exc)[:220]
        trials.append(trial)
        record["dev_fitting"] = {"attempts": fits.fits, "cache_hits": fits.hits}
        return trial

    card = spec.get("idea_card")
    pair = recipe_pair(card, table)
    comparison = None
    if pair:
        comparison = {"status": "unmeasured", "split": "development", "metric": spec["metric"],
                      "direction": "max" if table.binary else "min"}
        for role, recipe in pair.items():
            trial = evaluate(recipe, 1, card_recipe=True)
            trial["source"] = "card_" + role
            progress.checkpoint(work, spec, record)
            comparison[role + "_trial"] = trial["id"]
            if "score" in trial:
                comparison[role + "_score"] = trial["score"]
            else:
                comparison[role + "_error"] = trial["error"]
        if "method_score" in comparison and "control_score" in comparison:
            gain = (comparison["method_score"] - comparison["control_score"]) * (1 if table.binary else -1)
            comparison.update(status="measured", gain=gain, outcome="better" if gain > 0 else "worse" if gain < 0 else "tie")
            method_pred = predictions[comparison["method_trial"]]
            control_pred = predictions[comparison["control_trial"]]
            interval = table.paired_interval(method_pred, control_pred, deadline - time.monotonic())
            if interval["status"] == "estimated":
                path = work / "card_predictions.json"
                save(path, {"dev_sha256": hashlib.sha256((work / "dev.csv").read_bytes()).hexdigest(),
                            "order": "dev.csv", "method": method_pred.tolist(), "control": control_pred.tolist()})
                interval.update(predictions=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            comparison["gain_interval"] = interval
        record["card_comparison"] = comparison
        save(work / "solver_record.json", record)
        messages.append(user_message({"idea_card": card, "comparison": comparison,
                                      "request": "One more candidate slot is available in this round."}))

    cause = "no_valid_recipe"
    for round_no in range(1, 3):
        incumbent = any("score" in t for t in trials)
        try:
            reserve_s = min(5.0, max(0.0, deadline - time.monotonic()) / 4)
            proposal = propose(chat, messages, deadline - reserve_s)
        except PLANNER_ERRORS as exc:
            cause = type(exc).__name__
            if incumbent:
                record["recovery"] = {"strategy": "best_validated_recipe", "cause": cause}
            break
        if proposal.get("finish") is True and incumbent:
            break
        candidates = proposal.get("candidates", [])
        results = []
        if not isinstance(candidates, list) or not candidates:
            results.append({"error": "Expected a non-empty candidates array"})
        else:
            slots = 1 if pair and round_no == 1 else 3
            results = [evaluate(raw, round_no) for raw in candidates[:slots]]
        save(work / "solver_record.json", record)
        valid = [t for t in trials if "score" in t]
        feedback = {"development": results}
        if valid:
            leader = (max if table.binary else min)(valid, key=lambda t: t["score"])
            feedback.update(incumbent={"id": leader["id"], "recipe": leader["recipe"], "score": leader["score"]},
                            next_experiment="Propose a variant changing one setting of the incumbent. "
                            "Use other slots for different families or improvements. Avoid earlier rejected recipes.")
        messages.extend(
            [
                {"role": "assistant", "content": json.dumps(proposal)},
                user_message(feedback),
            ]
        )
    valid = [t for t in trials if "score" in t]
    if not valid:
        record["recovery"] = {"strategy": "local_linear_baseline", "cause": cause}
        fallback = evaluate({"family": "linear"}, round_no)
        fallback["source"] = "local_fallback"
        save(work / "solver_record.json", record)
        if "score" not in fallback:
            raise ValueError(f"Local fallback failed validation: {fallback['error']}")
        valid = [fallback]
        # A first-round outage may still leave ample time for a nonlinear comparison.
        remaining_s = deadline - time.monotonic()
        if (300 <= len(table.fit) <= 25_000 and len(table.cols) <= 100
                and remaining_s > max(10, 4 * fallback["fit_s"] + 3)):
            extra = evaluate({"family": "boosting"}, round_no)
            extra["source"] = "local_nonlinear_fallback"
            if "score" in extra:
                valid.append(extra)
                record["recovery"]["strategy"] = "local_validated_portfolio"
            save(work / "solver_record.json", record)
    if "recovery" not in record:
        local = []
        if not any(t["recipe"]["family"] == "linear" and
                   t["recipe"].get("strength", 1) == 1 and "top_k" not in t["recipe"] for t in valid):
            local.append(("linear_reference", {"family": "linear"}))
        compact = not table.binary and not table.cat and len(table.cols) <= 12
        rows = len(table.fit) + len(table.dev)
        degree_four = compact and math.comb(len(table.cols) + 4, 4) * rows <= 5_000_000
        if degree_four:
            local.append(("smooth_interactions", {"family": "polynomial", "degree": 4}))
        if compact and math.comb(len(table.cols) + 3, 3) * rows <= 5_000_000:
            local.append(("cubic_interactions", {"family": "polynomial", "degree": 3}))
        local.append(("regularized_linear", {"family": "linear", "strength": 10.0}))
        if degree_four and len(table.fit) >= 500:
            local.append(("sparse_interactions", {"family": "sparse_poly"}))
        temporal = spec.get("dev_sampling") in ("temporal", "time_series")
        # A single past window need not rank categorical recipes correctly under drift.
        # Preserve explicitly requested methods. Suppress only the automatic additions.
        def category_candidate(label, family, available=True):
            recipe = {"family": family}
            if table.recipe_key(recipe) in seen:
                return
            if temporal or not available:
                reason = "temporal_requires_explicit_recipe" if temporal else "missing_optional_dependency"
                record.setdefault("skipped_local", []).append({"recipe": recipe, "reason": reason})
            else:
                local.append((label, recipe))

        if table.can_widen_categories():
            category_candidate("wide_categories", "linear_wide")
        if table.cat and len(table.fit) <= 50_000 and len(table.cols) <= 100:
            from importlib.util import find_spec
            category_candidate("native_categories", "catboost", find_spec("catboost") is not None)
        if table.has_numeric_missing():
            local.append(("missing_indicators", {"family": "linear_missing"}))
        local.extend(("refit_capacity", recipe) for recipe in table.refit_alternatives(valid))
        import recipes
        local.extend(recipes.candidates(table))
        for source, candidate in local:
            candidate_key = table.recipe_key(candidate)
            if candidate_key in seen:
                continue
            required_s = 2 * max(t["fit_s"] for t in valid) + 3
            if candidate["family"] in ("sparse_poly", "catboost"):
                required_s = max(required_s, 12.0)
            if deadline - time.monotonic() <= required_s:
                record.setdefault("skipped_local", []).append({"recipe": candidate, "reason": "refit_budget"})
                continue
            trial = evaluate(candidate, round_no + 1)
            trial["source"] = source
            if "score" in trial:
                valid.append(trial)
    record["selection_remaining_s"] = deadline - time.monotonic()
    recipe, score, audit = table.select_submission(valid, predictions, record["selection_remaining_s"])
    record["ensemble_selection"] = audit
    recipe, score = refit_validated(table, recipe, score, valid, record, deadline)
    archive = save_predictions(table, valid, recipe, predictions)
    save(work / "recipe.json", recipe)
    submission_hash = hashlib.sha256((work / "submission.csv").read_bytes()).hexdigest()
    answer = {"action": "finish", "selected": recipe, "development_score": score}
    return (
        1,
        answer,
        dict(
            selected=recipe,
            development_score=score,
            submission="submission.csv",
            submission_sha256=submission_hash,
            development_predictions=archive,
            recipe="recipe.json",
            **({"idea_card": card, "card_comparison": comparison} if pair else {}),
        ),
    )


def curve_forecast(spec, observations, best):
    """Conservative two-point extrapolation for sample-count learning curves."""
    high, latest = best["level"], best["loss"]
    prior = [o for o in observations if o["candidate"] == best["candidate"] and o["level"] < high]
    target = spec["target_level"]
    if spec.get("level_unit") != "training_examples" or not prior or target <= high:
        return latest, "last_observation"
    prev = max(prior, key=lambda o: o["level"])
    low, earlier = prev["level"], prev["loss"]
    if low <= 0 or earlier <= latest or latest <= 0:
        return latest, "last_observation"
    # L(n) = a + b/sqrt(n); extrapolate at most one observed log interval.
    horizon = min(target, high * (high / low))
    ratio = (1 / math.sqrt(high) - 1 / math.sqrt(horizon)) / (1 / math.sqrt(low) - 1 / math.sqrt(high))
    return max(0.0, latest - (earlier - latest) * ratio), "inverse_sqrt_two_point"


def observe(work, step, action, record, deadline):
    save(work / f"action-{step}.json", action)
    path = work / f"observation-{step}.json"
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for observation")
        time.sleep(0.025)
    value = json.loads(path.read_text())
    record["trials"].append({"action": action, "observation": value})
    save(work / "solver_record.json", record)
    return value


def search_card_pair(spec):
    card = spec.get("idea_card")
    if not isinstance(card, dict) or "candidate_pair" not in card:
        return None
    if not all(isinstance(card.get(k), str) and card[k].strip() for k in ("research_question", "method")):
        raise ValueError("A configuration card requires research_question and method")
    profile = spec.get("search_profile", "direct")
    if profile not in ("direct", "hypothesis", "robust-hypothesis"):
        raise ValueError("Unknown configuration search profile")
    pair = card["candidate_pair"]
    if not isinstance(pair, dict) or not all(isinstance(pair.get(k), str) and pair[k] in spec["candidates"]
                                             for k in ("control", "method")):
        raise ValueError("Card must name two available candidate IDs")
    if pair["control"] == pair["method"] or spec["max_probes"] < 2:
        raise ValueError("Card comparison requires two distinct candidates and two probes")
    if profile != "direct" and (pair.get("expected") not in ("better", "worse")
                                    or not isinstance(pair.get("reason"), str) or not pair["reason"].strip()):
        raise ValueError("A hypothesis pair requires the method's expected direction and reason")
    if profile == "robust-hypothesis":
        anchor = spec.get("default")
        if anchor not in spec["candidates"]:
            raise ValueError("Missing robust anchor")
        if anchor not in (pair["control"], pair["method"]):
            if (spec["max_probes"] < 3 or pair.get("control_expected") not in ("better", "worse")
                    or not isinstance(pair.get("control_reason"), str) or not pair["control_reason"].strip()):
                raise ValueError("A non-anchor pair needs three probes and a control prediction versus default")
    return pair


def scheduled_candidates(spec, pair):
    if not pair:
        return []
    control, method = pair["control"], pair["method"]
    order = [control, method]
    robust = spec.get("search_profile") == "robust-hypothesis"
    if robust:
        order = list(dict.fromkeys([spec["default"], control, method]))
    schedule = [{"candidate": order[0]}]
    if spec.get("search_profile", "direct") == "direct":
        return schedule + [{"candidate": method}]
    if order[0] == method:
        # The benchmark requires the method first if it is the default.
        inverse = "worse" if pair["expected"] == "better" else "better"
        return schedule + [dict(candidate=control, expected=inverse, reason=pair["reason"])]
    if order[0] != control:
        schedule.append(dict(candidate=control, expected=pair["control_expected"], reason=pair["control_reason"]))
    return schedule + [dict(candidate=method, expected=pair["expected"], reason=pair["reason"])]


def configuration_search(work, spec, chat, record, deadline):
    robust = spec.get("search_profile") == "robust-hypothesis"
    prompt = ('Choose one configuration at a time to optimize the stated metric on new data. '
              'Return {"candidate":"ID"} from the available list, or {"finish":true} after a probe. ')
    if robust:
        prompt += ('Start with the listed default anchor. The runner selects the highest-ranked eligible '
                   'configuration. A challenger must improve the dev metric over the anchor and keep positive '
                   'paired mean utility gain after omitting any one development group. Use the stability '
                   'summary to seek improvements that carry across groups.')
    else:
        prompt += 'The runner returns dev scores and submits the best measured configuration.'
    hypothesis = robust or spec.get("search_profile") == "hypothesis"
    if hypothesis:
        prompt += (' Use the first probe as an anchor. After that, test a change against the best observed '
                   'candidate. Include "expected":"better" or "worse" and a short "reason" before seeing '
                   'the result. A tie refutes either strict prediction. Prefer changing one setting. '
                   'After a refutation, use the evidence to revise the next hypothesis.')
    public = {key: spec[key] for key in ("instruction", "metric", "direction", "default", "candidates", "max_probes")}
    pair = search_card_pair(spec)
    schedule = scheduled_candidates(spec, pair)
    factorial = factorial_schedule(spec, pair)
    schedule.extend(factorial)
    if pair is not None:
        public["idea_card"] = spec["idea_card"]
    messages = [{"role": "system", "content": prompt}, user_message(public)]
    scores = {}
    stable_winner = None
    duplicate_retried = False
    recovering = False
    reserve = 3.0
    choose = max if spec["direction"] == "max" else min
    for step in range(1, spec["max_probes"] + 1):
        remaining = [name for name in spec["candidates"] if name not in scores]
        if robust and not scores:
            remaining = [spec["default"]]
        if not remaining:
            break
        messages.append(user_message({"available": remaining, "observed": scores, "probes_left": spec["max_probes"] - len(scores)}))
        action = {"action": "probe"}
        if not recovering:
            try:
                if step <= len(schedule):
                    answer = schedule[step - 1]
                else:
                    answer = propose(chat, messages, deadline - 2)
                if answer.get("finish") is True and scores:
                    break
                name = answer.get("candidate")
                if isinstance(name, str) and name in scores and not duplicate_retried and time.monotonic() < deadline - 3:
                    duplicate_retried = True
                    record["repeated_proposal"] = {"candidate": name, "step": step}
                    messages.extend([{"role": "assistant", "content": json.dumps(answer)},
                                     user_message({"error": "Candidate already measured. Choose an available ID or finish.",
                                                   "available": remaining})])
                    answer = propose(chat, messages, deadline - 2)
                    if answer.get("finish") is True:
                        break
                    name = answer.get("candidate")
                if not isinstance(name, str) or name not in remaining:
                    raise ValueError("Invalid search proposal")
                if hypothesis and scores:
                    reason, expected = answer.get("reason"), answer.get("expected")
                    if expected not in ("better", "worse") or not isinstance(reason, str) or not reason.strip():
                        raise ValueError("Missing prospective search prediction")
                    parent = (answer.get("parent", schedule[step - 2]["candidate"])
                              if step <= len(schedule) else choose(scores, key=scores.get))
                    action["hypothesis"] = dict(parent=parent, expected=expected,
                                                reason=reason.strip())
            except PLANNER_ERRORS as exc:
                strategy = ("best_stable_observed" if robust else "best_observed") if scores else "probe_default"
                record["recovery"] = {"strategy": strategy, "cause": type(exc).__name__}
                recovering = True
        if recovering:
            if scores and (not spec.get("recover_search", True) or time.monotonic() + reserve >= deadline):
                break
            name = diverse_candidate(spec, scores)
            if scores and hypothesis:
                parent = stable_winner if robust else choose(scores, key=scores.get)
                action["hypothesis"] = dict(parent=parent, expected="better", reason=(
                    "Test whether the most distant unmeasured parameter setting improves on the incumbent."))
            if scores:
                record["recovery"]["strategy"] = "diverse_search"
            record["recovery"].setdefault("local_candidates", []).append(name)
            answer = {"candidate": name, **action.get("hypothesis", {})}
        action["candidate"] = name
        started = time.monotonic()
        observation = observe(work, step, action, record, deadline)
        reserve = max(reserve, 2 + 3 * (time.monotonic() - started))
        if observation.get("candidate") != name or not math.isfinite(observation["value"]):
            raise ValueError("Invalid search observation")
        scores[name] = observation["value"]
        progress.checkpoint(work, spec, record)
        messages.append({"role": "assistant", "content": json.dumps(
            answer if "hypothesis" in action else {"candidate": name})})
        if robust:
            stability = observation["stability"]
            stable_winner = stability["recommended"]
            if stable_winner not in scores or stability["anchor"] != spec["default"]:
                raise ValueError("Invalid group stability recommendation")
            messages.append(user_message({"development_stability": stability}))
        if "diagnostics" in observation:
            messages.append(user_message({"development_diagnostics": observation["diagnostics"]}))
        if "comparison" in observation:
            messages.append(user_message(observation["comparison"]))
    raw_winner = choose(scores, key=scores.get)
    winner = stable_winner if robust else raw_winner
    final = {"action": "finish", "candidate": winner}
    details = dict(selected=winner, config=spec["candidates"][winner],
                   probes=len(scores), development_score=scores[winner])
    if pair is not None:
        method_score, control_score = scores[pair["method"]], scores[pair["control"]]
        gain = (method_score - control_score) * (1 if spec["direction"] == "max" else -1)
        details.update(idea_card=spec["idea_card"], card_comparison={
            "status": "measured", "split": "development", "metric": spec["metric"], "direction": spec["direction"],
            "method_candidate": pair["method"], "control_candidate": pair["control"],
            "method_score": method_score, "control_score": control_score, "gain": gain,
            "outcome": "better" if gain > 0 else "worse" if gain < 0 else "tie"})
    if robust:
        details["unfiltered_dev_winner"] = raw_winner
    if factorial:
        details["factorial_comparison"] = factorial_effect(spec, scores)
    return len(scores) + 1, final, details


def recovery_forecast(spec, observations, best):
    forecast, method = curve_forecast(spec, observations, best)
    if method != "inverse_sqrt_two_point":
        return forecast, method
    high, latest = best["level"], best["loss"]
    prior = max((o for o in observations if o["candidate"] == best["candidate"] and o["level"] < high),
                key=lambda o: o["level"])
    ratio = high / prior["level"]
    horizon = min(spec["target_level"] / high, ratio)
    return latest * (latest / prior["loss"]) ** (math.log(horizon) / math.log(ratio)), "power_law_two_point"


def rescue_probes(work, spec, record, deadline, seen):
    """Use a two-rung successive-halving schedule after a provider failure."""
    levels = sorted(set(spec["cheap_levels"]))
    limit = spec["max_probes"]
    if (len(levels) != 2 or not 0 < levels[0] < levels[1] < spec["target_level"]
            or limit < 2 or len(seen) >= limit or len(record["trials"]) != len(seen)):
        return
    low, high = levels
    warm = any(level == high for _, level in seen)
    if warm and (not spec.get("resume_rungs", True) or all((name, high) in seen for name in spec["candidates"])):
        return
    screen = min(len(spec["candidates"]), max(1, (limit * 2) // 3))
    # Bound new work relative to both the deadline and the last measured probe.
    reserve = 3.0

    def probe(name, level, hypothesis):
        nonlocal reserve
        if len(seen) >= limit or time.monotonic() + reserve >= deadline or (name, level) in seen:
            return False
        start = time.monotonic()
        action = {"action": "probe", "candidate": name, "level": level, "hypothesis": hypothesis}
        value = observe(work, len(seen) + 1, action, record, deadline)
        if (value.get("candidate") != name or value.get("level") != level
                or not math.isfinite(value["loss"])):
            raise ValueError("Invalid fallback observation")
        seen.add((name, level))
        reserve = max(reserve, 2 + 3 * (time.monotonic() - start))
        record.setdefault("fallback_probes", []).append({"candidate": name, "level": level})
        progress.checkpoint(work, spec, record)
        return True

    for name in spec["candidates"]:
        if sum(level == low for _, level in seen) >= screen or (warm and len(seen) >= limit - 1):
            break
        if (name, low) not in seen and not probe(name, low, "Screen this candidate at the lower cheap level."):
            break
    screened = sorted((t["observation"] for t in record["trials"] if t["observation"]["level"] == low),
                      key=lambda row: row["loss"])
    for row in screened:
        if (row["candidate"], high) in seen:
            continue
        if not probe(row["candidate"], high, "Check whether a low-loss survivor remains competitive at higher cost."):
            break


def curve_plan(spec):
    card = spec.get("idea_card")
    if not isinstance(card, dict) or "curve_pair" not in card:
        return None
    pair = card["curve_pair"]
    if (not all(isinstance(card.get(k), str) and card[k].strip() for k in ("research_question", "method"))
            or not isinstance(pair, dict) or set(pair) != {"method", "control", "levels"}
            or any(not isinstance(pair[k], str) or pair[k] not in spec["candidates"] for k in ("method", "control"))
            or pair["method"] == pair["control"]):
        raise ValueError("A curve pair requires a question, method and two distinct candidates")
    levels = pair["levels"]
    if (not isinstance(levels, list) or not levels or len(levels) * 2 > spec["max_probes"]
            or any(type(v) is not int or v not in spec["cheap_levels"] or v >= spec["target_level"] for v in levels)
            or levels != sorted(set(levels))):
        raise ValueError("Expected distinct ascending cheap levels within the probe budget")
    return pair


def probe_curve_pair(work, spec, pair, messages, record, deadline, seen):
    result = {"split": "development", "direction": "min", "metric": spec["loss"],
              "method_candidate": pair["method"], "control_candidate": pair["control"],
              "levels": [], "status": "unmeasured"}
    record["curve_comparison"] = result
    for level in pair["levels"]:
        row = {"level": level, "status": "unmeasured"}
        result["levels"].append(row)
        for role in ("control", "method"):
            name = pair[role]
            action = {"action": "probe", "candidate": name, "level": level,
                      "hypothesis": f"Measure card {role} at the matched level {level}."}
            observation = observe(work, len(seen) + 1, action, record, deadline)
            if (observation.get("candidate") != name or observation.get("level") != level
                    or not math.isfinite(observation["loss"])):
                raise ValueError("Observation does not match the card probe")
            seen.add((name, level))
            row[role + "_score"] = observation["loss"]
            progress.checkpoint(work, spec, record)
            messages.extend([{"role": "assistant", "content": json.dumps(action)}, user_message(observation)])
        gain = row["control_score"] - row["method_score"]
        row.update(status="measured", gain=gain, outcome="better" if gain > 0 else "worse" if gain < 0 else "tie")
    result["status"] = "measured"
    return {"idea_card": spec["idea_card"], "curve_comparison": result}


def research(work, spec, chat, record, deadline):
    public = {k: spec[k] for k in ("candidates", "cheap_levels", "target_level", "loss", "max_probes")}
    if "level_unit" in spec:
        public["level_unit"] = spec["level_unit"]
    messages = [{"role": "system", "content": RESEARCH_PROMPT}, user_message(public)]
    seen = set()

    card_details = {}
    pair = curve_plan(spec)
    if pair:
        messages.append(user_message({"idea_card": spec["idea_card"]}))
        card_details = probe_curve_pair(work, spec, pair, messages, record, deadline, seen)
        messages.append(user_message({"curve_comparison": record["curve_comparison"]}))

    def finish_from_observations(cause):
        observations = [t["observation"] for t in record["trials"]]
        level = max(obs["level"] for obs in observations)
        best = min((obs for obs in observations if obs["level"] == level), key=lambda obs: obs["loss"])
        forecast, method = recovery_forecast(spec, observations, best)
        record["recovery"] = {"strategy": "lowest_loss_at_highest_observed_level", "cause": cause,
                              "forecast_method": method}
        if record.get("fallback_probes"):
            record["recovery"].update(schedule="successive_halving", probes=record["fallback_probes"])
        answer = {"action": "finish", "candidate": best["candidate"], "predicted_loss": forecast,
                  "conclusion": f"Lowest observed loss at level {level}; forecast method: {method}."}
        return len(seen) + 1, answer, dict(selected=best["candidate"], predicted_loss=forecast,
                                          forecast_basis="observations", probes=len(seen), **card_details)

    for step in range(len(seen) + 1, spec["max_probes"] + 2):
        remaining = spec["max_probes"] - len(seen)
        allowed = [[name, level] for name in spec["candidates"] for level in spec["cheap_levels"]
                   if remaining and (name, level) not in seen]
        messages.append(user_message({"remaining_probes": remaining, "allowed_probes": allowed,
                                      "allowed_actions": ["probe", "finish"] if allowed else ["finish"]}))
        for retry in range(2):
            try:
                a = propose(chat, messages, deadline - min(6, max(0, deadline - time.monotonic()) / 4))
            except PLANNER_ERRORS as exc:
                rescue_probes(work, spec, record, deadline, seen)
                if not seen:
                    raise
                return finish_from_observations(type(exc).__name__)
            name = a.get("candidate")
            if isinstance(name, str) and name in spec["candidates"]:
                if a.get("action") == "finish" and isinstance(a.get("conclusion"), str) and a["conclusion"].strip():
                    v = a.get("predicted_loss")
                    if grounded_forecast(spec, seen, name, v):
                        observations = [t["observation"] for t in record["trials"] if t["observation"]["candidate"] == name]
                        details = dict(selected=name, predicted_loss=v, probes=len(seen), **card_details)
                        details["forecast_basis"] = "observations" if observations else "prior_only"
                        if observations:
                            highest = max(observations, key=lambda o: o["level"])
                            reference, method = recovery_forecast(spec, observations, highest)
                            if method == "power_law_two_point":
                                calibration = {"planner": v, "reference": reference, "planner_weight": 0.5,
                                               "reference_method": method}
                                v = (v + reference) / 2
                                record["forecast_calibration"] = calibration
                                details.update(predicted_loss=v, forecast_calibration=calibration)
                                conclusion = (f"Selected {name}. At {highest['level']} training examples its observed "
                                              f"loss was {highest['loss']:.8g}. The combined target forecast is {v:.8g}.")
                                a = dict(a, predicted_loss=v, conclusion=conclusion)
                        return step, a, details
                if (
                    a.get("action") == "probe"
                    and type(a.get("level")) is int and a["level"] in spec["cheap_levels"]
                    and (name, a["level"]) not in seen
                    and len(seen) < spec["max_probes"]
                    and isinstance(a.get("hypothesis"), str) and a["hypothesis"].strip()
                ):
                    break
            messages.append(
                user_message(
                    {"error": "Invalid action. Respect the remaining budget and levels. After probes, finish "
                              "with an observed candidate. For error rates, use a forecast in [0,1]."}
                )
            )
        else:
            if seen:
                return finish_from_observations("invalid_research_action")
            raise ValueError("No valid research action")
        seen.add((name, a["level"]))
        value = observe(work, step, a, record, deadline)
        if (value.get("candidate") != name or value.get("level") != a["level"]
                or type(value.get("loss")) not in (int, float) or not math.isfinite(value["loss"])):
            raise ValueError("Invalid research observation")
        progress.checkpoint(work, spec, record)
        feedback = dict(value)
        forecast, method = curve_forecast(spec, [t["observation"] for t in record["trials"]], value)
        if method != "last_observation":
            feedback.update(reference_target_loss=forecast, reference_method=method)
        messages.extend([{"role": "assistant", "content": json.dumps(a)}, user_message(feedback)])
    raise ValueError("No final research decision")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, default=Path.cwd())
    ap.add_argument("--model")
    ap.add_argument("--deadline-monotonic", type=float, help="Local harness deadline from time.monotonic()")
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
    if (any((work / name).exists() for name in ("action-1.json", "handoff.json", "evidence.json",
                                                "checkpoint.json", "partial_handoff.json", "development.npz",
                                                "pending_finish.json", "solver_record.json"))
            or spec["kind"] == "tabular" and any((work / name).exists() for name in
                                                 ("submission.csv", "submission.partial", "recipe.json"))
            or any(work.glob("program-*.py"))):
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
    chat = Chat(model, url, key, command, os.getenv("MLE_REASONING_EFFORT"), work / "planner_calls",
                command_timeout=420 if spec["kind"] == "code-research" else 120)
    start = time.monotonic()
    deadline = start + spec.get("budget_s", 240)
    if args.deadline_monotonic is not None:
        if not math.isfinite(args.deadline_monotonic):
            ap.error("The harness deadline must be finite")
        deadline = min(deadline, args.deadline_monotonic)
    import evidence

    source = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (HERE / "run.py", HERE / "provider.py", HERE / "tabular.py", HERE / "evidence.py",
                  HERE / "recipes.py", HERE / "planning.py", HERE / "sampling.py", HERE / "validation.py",
                  HERE / "progress.py")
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
        if spec["kind"] == "code-research":
            import code_research
            record["source_sha256"]["code_research.py"] = evidence.sha(HERE / "code_research.py")
            record["source_sha256"]["program_tools.py"] = evidence.sha(HERE / "program_tools.py")
            step, answer, details = code_research.run(work, spec, chat, record, deadline, observe, propose)
        elif spec["kind"] == "search":
            step, answer, details = configuration_search(work, spec, chat, record, deadline)
        elif spec["kind"] == "research":
            step, answer, details = research(work, spec, chat, record, deadline)
        elif spec["kind"] == "tabular":
            step, answer, details = tabular(work, spec, chat, record, deadline)
        else:
            raise ValueError(f"Unsupported task kind: {spec['kind']}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Solver budget exhausted")
        record["elapsed_s"] = time.monotonic() - start
        record["status"] = "ok"
        record["planner_usage"] = token_usage(chat.calls, chat.sequence)
        details["planner_usage"] = record["planner_usage"]
        if "recovery" in record:
            details["recovery"] = record["recovery"]
        if "idea_card" in details:
            details["execution"] = {"budget_s": spec.get("budget_s", 240), "elapsed_s": record["elapsed_s"],
                                    "probes_used": len(record["trials"])}
        save(work / "solver_record.json", record)
        handoff = dict(model=model, task_kind=spec["kind"], trace="solver_record.json",
                       evidence="evidence.json", **details)
        save(work / "handoff.json", handoff)
        pending = work / "pending_finish.json"
        save(pending, answer)
        save(work / "evidence.json", evidence.prepare(work, spec, record, handoff, step, pending))
        if time.monotonic() >= deadline:
            raise TimeoutError("Solver budget exhausted before handoff")
        (work / "checkpoint.json").unlink(missing_ok=True)
        pending.replace(work / f"action-{step}.json")
    except Exception as exc:
        # A failed publication must not leave a success packet next to a partial result.
        for name in ("handoff.json", "pending_finish.json", "evidence.json"):
            (work / name).unlink(missing_ok=True)
        if spec["kind"] == "tabular":
            for name in ("submission.csv", "submission.partial"):
                (work / name).unlink(missing_ok=True)
        record.update(status="failed", error=type(exc).__name__, elapsed_s=time.monotonic() - start)
        record["planner_usage"] = token_usage(chat.calls, chat.sequence)
        save(work / "solver_record.json", record)
        if isinstance(spec.get("idea_card"), dict):
            save(work / "partial_handoff.json", progress.make(spec, record, interrupted=True))
        raise


if __name__ == "__main__":
    main()
