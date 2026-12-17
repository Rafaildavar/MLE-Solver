"""Four model-authored experiments, with either live feedback or a precommitted batch."""

import ast
import io
import tokenize
import json
import subprocess
import time


def message(obj, role="user"):
    return {
        "role": role,
        "content": json.dumps(obj, ensure_ascii=False, allow_nan=False),
    }


def compare_experiments(trials, development, direction):
    """Use only the final public dev measurements, also in precommit mode."""
    scores = {row["index"]: row["score"] for row in development if "score" in row}
    comparisons = []
    for trial in trials:
        index = trial["observation"]["trial"]
        proposal = trial["action"]["proposal"]
        parent = proposal.get("parent")
        expected = proposal.get("expected")
        comparison = {"trial": index, "parent": parent, "hypothesis": proposal.get("hypothesis"),
                      "expected": expected, "kind": proposal.get("kind"), "outcome": "unmeasured"}
        if index in scores and type(parent) is int and parent in scores and expected in ("better", "worse"):
            delta = (scores[index] - scores[parent]) * (1 if direction == "max" else -1)
            outcome = "better" if delta > 0 else "worse" if delta < 0 else "tie"
            comparison.update(parent_score=scores[parent], score=scores[index], gain=delta,
                              outcome=outcome, supported=outcome == expected)
        comparisons.append(comparison)
    return comparisons


def use_provided_numpy(source):
    """Preserve edit anchors and all imports except a standalone redundant np binding."""
    if not isinstance(source, str) or "import numpy as np" not in source:
        return source
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError):
        return source
    nodes = list(ast.walk(tree))
    if any((isinstance(n, ast.Name) and n.id == "np" and isinstance(n.ctx, (ast.Store, ast.Del)))
           or (isinstance(n, ast.arg) and n.arg == "np")
           or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "np")
           or (isinstance(n, ast.alias) and n.asname == "np" and n.name != "numpy") for n in nodes):
        return source
    lines = source.splitlines(keepends=True)
    for node in nodes:
        if isinstance(node, ast.Import) and lines[node.lineno - 1].strip() == "import numpy as np":
            line = lines[node.lineno - 1]
            lines[node.lineno - 1] = line.replace("import numpy as np", "" if node in tree.body else "pass")
    return "".join(lines)


def align_control_edit(source, edits):
    """Match each anchor in the intermediate program produced by all preceding edits."""
    if not isinstance(source, str) or not isinstance(edits, list) or not 1 <= len(edits) <= 32:
        return edits
    aligned = []
    for edit in edits:
        if not isinstance(edit, dict):
            return edits
        old, new = edit.get("old"), edit.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str):
            return edits
        if old not in source:
            edit = align_statement(source, edit)
            old, new = edit["old"], edit["new"]
        if source.count(old) != 1:
            return edits
        aligned.append(edit)
        source = source.replace(old, new, 1)
    return aligned


def align_statement(source, edit):
    """Align one uniquely identifiable statement without changing any tokens in the anchor."""
    old, new = edit["old"], edit["new"]
    if len(old.splitlines()) != 1 or len(new.splitlines()) != 1:
        return edit

    def tokens(statement):
        return [(t.type, t.string) for t in tokenize.generate_tokens(io.StringIO(statement).readline)
                if t.type not in (tokenize.ENDMARKER, tokenize.NEWLINE)]

    try:
        tree = ast.parse(source)
        target = tokens(old.strip())
    except (SyntaxError, ValueError, tokenize.TokenError):
        return edit
    matches = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.Return)) and node.lineno == node.end_lineno:
            segment = ast.get_source_segment(source, node)
            if tokens(segment) == target:
                matches.append(segment)
    if len(matches) == 1 and source.count(matches[0]) == 1:
        return {"old": matches[0], "new": new.strip()}
    return edit


def prepare_card_control(proposal, trial, remaining, observation):
    """Reserve the next existing probe for a control specified in the method proposal."""
    if "error" in observation:
        return None, "method_failed"
    if not remaining:
        return None, "probe_budget_exhausted"
    plan = proposal["paired_control"]
    if not isinstance(plan, dict):
        return None, "invalid_control_plan"
    edits, hypothesis, expected = (plan.get(k) for k in ("edits", "hypothesis", "expected"))
    if (not isinstance(hypothesis, str)
            or not hypothesis.strip() or expected not in ("better", "worse")):
        return None, "invalid_control_plan"
    control = {"parent": trial, "kind": "ablation", "expected": expected, "hypothesis": hypothesis,
               "evidence": "Control declared in the parent proposal before scoring."}
    if "source" in plan:
        if "edits" in plan or not isinstance(plan["source"], str) or not plan["source"].strip():
            return None, "invalid_control_plan"
        control["source"] = plan["source"]
    elif isinstance(edits, list) and edits:
        control["edits"] = align_control_edit(proposal.get("source"), edits)
    else:
        return None, "invalid_control_plan"
    return control, None


def card_ablation_result(spec, development, method, control, reason):
    result = {"status": "unmeasured", "split": "development", "metric": spec["metric"],
              "direction": spec["direction"], "method_trial": method, "control_trial": control}
    rows = {r["index"]: r for r in development}
    for role, index in (("method", method), ("control", control)):
        row = rows.get(index, {})
        if "score" in row:
            result[f"{role}_score"] = row["score"]
        elif "error" in row:
            result[f"{role}_error"] = row["error"]
    if "method_score" in result and "control_score" in result:
        gain = (result["method_score"] - result["control_score"]) * (1 if spec["direction"] == "max" else -1)
        result.update(status="measured", gain=gain, outcome="better" if gain > 0 else "worse" if gain < 0 else "tie")
    else:
        if reason is None:
            reason = next((f"{role}_failed" for role in ("method", "control") if f"{role}_error" in result),
                          "missing_measurement")
        result["reason"] = reason
    return result


def interrupted_card_result(spec, record):
    """Summarize only observations disclosed to this solver before termination."""
    development = []
    if "baseline_score" in spec:
        development.append({"index": 0, "score": spec["baseline_score"]})
    for trial in record["trials"]:
        observation = trial["observation"]
        if "development" in observation:
            development = observation["development"]
            break
        development.append({"index": observation["trial"], **observation})
    progress = record.get("card_progress", {})
    return card_ablation_result(spec, development, progress.get("method_trial"),
                                progress.get("control_trial"), progress.get("reason") or "run_interrupted")


def run(work, spec, chat, record, deadline, observe, propose):
    instructions = (
        "You are the research engineer. Write executable algorithms for the task using solve(train, query). "
        "Only use the input arguments to predict. Helpers are allowed. For each experiment reply with one JSON "
        "object: parent (trial index, baseline=0), kind (method, revision or ablation), hypothesis "
        "(short falsifiable technical claim), evidence (short observation motivating it), expected (better or worse "
        "than parent), and either source (full Python source) or edits (a list of unique literal {old,new} replacements "
        "on the parent source). Deliver a component ablation as one of your experiments. Use fresh code, not a "
        "catalog ID. Each attempt consumes one slot, including errors. Ties retain the earlier candidate. "
        "The final call requests a brief empirical conclusion. Selection is made by development metric only."
    )
    profile = spec.get("research_profile")
    if profile == "slice-hypothesis":
        instructions += (
            ' For each experiment, choose a measured parent and add "slice" (one key from that parent\'s '
            'error_slices), "reason" (a single concrete causal prediction), and "mase_direction" '
            '("lower" or "higher" relative to that parent on that slice).'
        )
    if profile == "early-branch":
        instructions += (
            ' Give probes 1 and 2 a short "mechanism" describing the operative algorithm. '
            'Probe 2 must be a new method with parent 0 and use a different mechanism from probe 1. '
            'Reserve probe 3 or 4 for the component ablation.'
        )
    if profile == "arc-repair":
        instructions += (
            " The numerical worker provides np and the listed builtins. Use no other imports, "
            "no try/except and only function definitions at module level. Always return a list of "
            "one or two rectangular grids with native integer cells between 0 and 9. Return a complete "
            "source program for a standalone method. For an edit, set replace_function to the name of "
            "one existing function on the parent and put only its complete replacement definition in source. "
            "Reuse the other helpers and use only an index listed in available_parents. Probe one new rule "
            "grounded in a development witness or a demonstrated transformation. If a probe fails, "
            "use the next scheduled probe to repair it from repair_parent. Address the concrete error "
            "and keep the mechanism fixed where possible. In this profile repair takes priority "
            "over the default ablation request. Consider variable grid sizes and empty object sets."
        )
    card = spec.get("idea_card")
    if card is not None:
        if not isinstance(card, dict) or not all(isinstance(card.get(k), str) and card[k].strip()
                                                 for k in ("research_question", "method")):
            raise ValueError("idea_card requires a research_question and method")
        instructions += " Implement the one selected idea_card within its stated question, method and experiment plan."
    ablation = card is not None and "ablation" in card
    pair_enabled = ablation and profile in (None, "adaptive")
    if ablation and (not isinstance(card["ablation"], str) or not card["ablation"].strip()):
        raise ValueError("idea_card.ablation must describe the requested control")
    if pair_enabled:
        instructions += (
            " Implement the card's method early enough to leave one probe for its specified control. "
            "In the method proposal include paired_control with edits (literal replacements on that method), "
            "hypothesis and expected (better or worse for the control relative to the method). "
            "For a complete control program, supply source instead of edits in paired_control. "
            "Alternatively set paired_control to {existing_trial: N} if that earlier program is the card's "
            "exact control on this run (0 is the supplied baseline). "
            "The first declaration fixes the comparison. The solver uses the next probe to run that control. "
            "Distinct benchmark winners can be explored within the remaining budget."
        )
    method_trial = control_trial = pending_control = None
    pair_reason = "control_not_declared" if pair_enabled else "profile_manages_probes"
    if ablation:
        record["card_progress"] = {"method_trial": None, "control_trial": None, "reason": pair_reason}
    messages = [{"role": "system", "content": instructions}, message(spec)]
    for i in range(1, spec["max_probes"] + 1):
        messages.append(
            message(
                {
                    "experiment": i,
                    "remaining_including_this": spec["max_probes"] - i + 1,
                }
            )
        )
        if pending_control is not None:
            action, pending_control = pending_control, None
            control_trial = i
        elif i == 1 and "initial_proposal" in spec:
            action = spec["initial_proposal"]
        else:
            action = propose(chat, messages, deadline)
        if spec.get("python_interface", {}).get("numpy") and profile != "arc-repair" and "source" in action:
            source = use_provided_numpy(action["source"])
            if source != action["source"]:
                record.setdefault("program_adaptations", []).append({"trial": i, "change": "use_provided_numpy"})
                action = dict(action, source=source)
        observation = observe(
            work, i, {"action": "experiment", "proposal": action}, record, deadline
        )
        if pair_enabled and method_trial is None and "paired_control" in action:
            method_trial = i
            plan = action["paired_control"]
            if isinstance(plan, dict) and "existing_trial" in plan:
                ref = plan["existing_trial"]
                if set(plan) == {"existing_trial"} and type(ref) is int and 0 <= ref < i:
                    control_trial, pair_reason = ref, None
                else:
                    pair_reason = "invalid_control_reference"
            else:
                pending_control, pair_reason = prepare_card_control(action, i, spec["max_probes"] - i, observation)
        if ablation:
            record["card_progress"] = {"method_trial": method_trial, "control_trial": control_trial,
                                       "reason": pair_reason}
        messages.extend([message(action, "assistant"), message(observation)])
    card_result = None
    if ablation:
        card_result = card_ablation_result(spec, observation["development"], method_trial, control_trial, pair_reason)
        messages.append(message({"card_ablation": card_result,
                                 "reporting_instruction": "Report this comparison for the selected card, including a missing measurement."}))
    messages.append(
        message(
            {
                "action": "conclude",
                "request": "Return {conclusion, limitation} based on the observed development results. No more proposals.",
            }
        )
    )
    reserve = min(2.0, max(0.0, deadline - time.monotonic()) / 4)
    try:
        answer = propose(chat, messages, deadline - reserve)
        if not all(isinstance(answer.get(k), str) and answer[k].strip() for k in ("conclusion", "limitation")):
            raise ValueError("Missing research conclusion or limitation")
    except (ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
        measured = {s["index"]: s["score"] for s in observation["development"] if "score" in s}
        winner = observation["winner"]
        answer = {
            "conclusion": (f"Development selected program {winner} with {spec['metric']} {measured[winner]:.8g}. "
                           f"The baseline scored {measured[0]:.8g}."),
            "limitation": "Only development measurements were available when the program was selected.",
        }
        record["recovery"] = {"strategy": "measured_development_conclusion", "cause": type(exc).__name__}
    finish = {
        "action": "finish",
        "selected": observation["winner"],
        "conclusion": answer["conclusion"],
        "limitation": answer["limitation"],
    }
    if card_result is not None:
        if card_result["status"] == "measured":
            finish["conclusion"] = (
                f"On development, the card method (trial {method_trial}) scored {card_result['method_score']:.8g} "
                f"and its control (trial {control_trial}) scored {card_result['control_score']:.8g} "
                f"on {spec['metric']}. The method's gain in the favorable direction was {card_result['gain']:.8g}."
            )
        else:
            finish["conclusion"] = f"The card comparison has no paired development result ({card_result['reason']})."
    handoff = {k: v for k, v in finish.items() if k != "action"}
    handoff["experiment_comparisons"] = compare_experiments(record["trials"], observation["development"], spec["direction"])
    if card is not None:
        handoff["idea_card"] = card
    if card_result is not None:
        handoff["card_ablation"] = card_result
    return i + 1, finish, handoff
