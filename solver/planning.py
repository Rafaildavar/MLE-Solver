"""Local policies for bounded configuration experiments. No access to evaluator data."""
import hashlib
import json
import math


def diverse_candidate(spec, scores):
    """Farthest-first traversal over mixed fields on comparable scales."""
    options = spec["candidates"]
    if not scores:
        return spec["default"]
    fields = sorted(set().union(*(set(row) for row in options.values())))
    scales = {}
    for key in fields:
        values = [row.get(key) for row in options.values()]
        if all(type(v) in (float, int) and math.isfinite(v) for v in values):
            scales[key] = max(values) - min(values)

    def distance(a, b):
        left, right = options[a], options[b]
        return math.fsum(abs(left[k] - right[k]) / scales[k] if scales.get(k)
                         else float(left.get(k) != right.get(k)) for k in fields)

    def priority(name):
        distances = [distance(name, prev) for prev in scores]
        tie = json.dumps([spec.get("seed", 0), name], sort_keys=True).encode()
        return min(distances), math.fsum(distances), hashlib.sha256(tie).digest()
    return max((name for name in options if name not in scores), key=priority)


def factorial_schedule(spec, pair):
    """Extend a prespecified diagonal with two single-coordinate interventions."""
    plan = (spec.get("idea_card") or {}).get("factorial")
    if plan is None:
        return []
    if not pair or not isinstance(plan, dict) or spec["max_probes"] < 4 or (
            set(plan) - {"first", "second", "first_reason", "second_reason", "first_expected", "second_expected"}):
        raise ValueError("A factorial card requires a diagonal pair and four probes")
    anchor = pair["control"]
    profile = spec.get("search_profile", "direct")
    if profile == "robust-hypothesis" and spec.get("default") != anchor:
        raise ValueError("Use the default as the factorial control for robust search")
    choices = spec["candidates"]
    ids = [anchor, plan.get("first"), plan.get("second"), pair["method"]]
    if any(not isinstance(n, str) or n not in choices for n in ids) or len(set(ids)) != 4:
        raise ValueError("Expected four distinct, available factorial candidates")
    base, first, second, method = [choices[n] for n in ids]
    if any(set(row) != set(base) for row in (first, second, method)):
        raise ValueError("Factorial candidates must have the same schema")
    changes = [{k: row[k] for k in row if row[k] != base[k]} for row in (first, second)]
    if not (all(len(c) == 1 for c in changes) and not (changes[0].keys() & changes[1].keys())
            and base | changes[0] | changes[1] == method):
        raise ValueError("The method must combine exactly the two isolated factor changes")
    result = []
    for role in ("first", "second"):
        row = dict(candidate=plan[role], parent=anchor)
        if profile != "direct":
            expected, reason = plan.get(role + "_expected"), plan.get(role + "_reason")
            if expected not in ("better", "worse") or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Each isolated factor needs an expected direction and a reason")
            row.update(expected=expected, reason=reason)
        result.append(row)
    return result


def factorial_effect(spec, scores):
    """Dev contrasts in the favorable direction. These four scores are correlated."""
    card = spec["idea_card"]
    pair, plan = card["candidate_pair"], card["factorial"]
    names = {role: pair[role] if role in ("control", "method") else plan[role]
             for role in ("control", "method", "first", "second")}
    values = {role: scores[name] for role, name in names.items()}
    sign = 1 if spec["direction"] == "max" else -1
    a = sign * (values["first"] - values["control"])
    b = sign * (values["second"] - values["control"])
    joint = sign * (values["method"] - values["control"])
    return {"status": "measured", "split": "development", "metric": spec["metric"],
            "direction": spec["direction"], "candidates": names, "scores": values,
            "first_gain": a, "second_gain": b, "joint_gain": joint,
            "first_given_second": joint - b, "second_given_first": joint - a,
            "interaction": joint - a - b}


def grounded_forecast(spec, seen, name, value):
    """Do not label a planner's unmeasured alternative as an empirical selection."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return False
    if seen and not any(candidate == name for candidate, _ in seen):
        return False
    if spec["loss"].strip().lower() in ("classification error (1 - accuracy)", "1 - auc"):
        return value <= 1
    return True
