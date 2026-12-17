"""Four model-authored experiments, with either live feedback or a precommitted batch."""

import ast
import io
import tokenize
import json
import subprocess
import time

from program_tools import equivalent, planned_variants, repair_shapes, statement_control
from progress import checkpoint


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


def numeric_compatibility(source, interface):
    """Adapt only supported numeric calls. Leave comments, literals and edit anchors intact."""
    if not isinstance(source, str) or not any(k in source for k in ("isnan", "np.nan", "full_like")):
        return source
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError):
        return source
    allowed = interface.get("numpy", ())
    if not isinstance(allowed, (tuple, list)) or not allowed:
        return source
    nodes = list(ast.walk(tree))
    bound = [n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))]
    bound += [n.arg for n in nodes if isinstance(n, ast.arg)]
    bound += [n.name for n in nodes if isinstance(n, ast.FunctionDef)]
    if "np" in bound or "float" in bound or any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes):
        return source

    def numpy_attr(node, name):
        return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "np" and node.attr == name)

    float_arrays = set()
    for node in nodes:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and bound.count(node.targets[0].id) == 1 and isinstance(node.value, ast.Call)
                and numpy_attr(node.value.func, "asarray")
                and any(k.arg == "dtype" and isinstance(k.value, ast.Name) and k.value.id == "float"
                        for k in node.value.keywords)):
            float_arrays.add(node.targets[0].id)

    replacements = []
    for node in nodes:
        if ("nan" not in allowed and "float" in interface.get("builtins", ())
                and numpy_attr(node, "nan") and isinstance(node.ctx, ast.Load)):
            replacements.append((node, "float('nan')"))
        if not isinstance(node, ast.Call) or node.keywords:
            continue
        if ("isnan" not in allowed and "asarray" in allowed and numpy_attr(node.func, "isnan") and len(node.args) == 1
                and isinstance(node.args[0], (ast.Name, ast.Subscript))):
            # Self-inequality is the NaN test for numerical scalars and arrays.
            replacements.append((node.func, "(lambda v: np.asarray(v) != np.asarray(v))"))
        if ("full_like" not in allowed and "full" in allowed and "shape" in interface.get("methods", ())
                and numpy_attr(node.func, "full_like") and len(node.args) == 2
                and isinstance(node.args[0], ast.Name) and node.args[0].id in float_arrays):
            replacements.append((node.func, "(lambda a, v: np.full(a.shape, v, dtype=float))"))
    # CPython AST columns count UTF-8 bytes. Only replace single-line spans.
    lines = source.encode().splitlines(keepends=True)
    for node, replacement in sorted(replacements, key=lambda p: (p[0].lineno, p[0].col_offset), reverse=True):
        if node.lineno == node.end_lineno:
            line = lines[node.lineno - 1]
            lines[node.lineno - 1] = line[:node.col_offset] + replacement.encode() + line[node.end_col_offset:]
    return b"".join(lines).decode()


def repeat_last_period(source, card):
    """Repair one unwrapped seasonal read only under an explicit last-period contract."""
    if not isinstance(source, str) or not card or card.get("seasonal_lag") != "repeat_last_period":
        return source
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return source

    def name(node):
        return node.id if isinstance(node, ast.Name) else None

    def assigns(stmt):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            return name(stmt.targets[0])
        return None

    def called(node, func):
        return (isinstance(node, ast.Call) and name(node.func) == func
                and len(node.args) == 1 and not node.keywords)

    solvers = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "solve"]
    if len(solvers) != 1 or len(solvers[0].args.args) != 2:
        return source
    fn = solvers[0]
    train, query = [arg.arg for arg in fn.args.args]
    nodes = list(ast.walk(fn))
    stores = [name(x) for x in nodes if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)]
    if (any(isinstance(x, ast.FunctionDef) and x is not fn for x in nodes)
            or set(stores) & {train, query, "np", "len", "range", "float"}):
        return source
    fields, arrays, sizes, guards = {}, {train}, {}, set()
    deltas = []
    for stmt in fn.body:
        dest = assigns(stmt)
        if dest and stores.count(dest) == 1:
            v = stmt.value
            if (isinstance(v, ast.Subscript) and name(v.value) == query
                    and isinstance(v.slice, ast.Constant) and v.slice.value in ("period", "horizon")):
                fields[v.slice.value] = dest
            if (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                    and name(v.func.value) == "np" and v.func.attr == "asarray"
                    and len(v.args) == 1 and name(v.args[0]) == train):
                arrays.add(dest)
            if called(v, "len") and name(v.args[0]) in arrays:
                sizes[dest] = name(v.args[0])
        period = fields.get("period")
        if not period:
            continue
        if isinstance(stmt, ast.If) and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return):
            check = stmt.test
            if (isinstance(check, ast.Compare) and len(check.ops) == 1 and isinstance(check.ops[0], ast.Lt)
                    and name(check.comparators[0]) == period and name(check.left) in sizes):
                guards.add((name(check.left), period))
        if (not isinstance(stmt, ast.For) or not called(stmt.iter, "range") or "horizon" not in fields
                or name(stmt.iter.args[0]) != fields["horizon"] or stores.count(name(stmt.target)) != 1):
            continue
        for line in stmt.body:
            ix = assigns(line)
            if not ix or stores.count(ix) != 1:
                continue
            expr = line.value
            if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)
                    and name(expr.right) == name(stmt.target) and isinstance(expr.left, ast.BinOp)
                    and isinstance(expr.left.op, ast.Sub) and name(expr.left.right) == period
                    and (name(expr.left.left), period) in guards):
                continue
            array = sizes[name(expr.left.left)]
            reads = [x for x in ast.walk(stmt) if isinstance(x, ast.Subscript)
                     and name(x.value) == array and name(x.slice) == ix and isinstance(x.ctx, ast.Load)]
            # Do not silently change a shared offset used by another part of the algorithm.
            if len(reads) != 1 or reads[0].lineno <= line.lineno:
                continue
            safe_uses = {reads[0].slice}
            for test in (x.test for x in stmt.body if isinstance(x, ast.If)):
                if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.GtE)
                        and name(test.left) == ix and isinstance(test.comparators[0], ast.Constant)
                        and test.comparators[0].value == 0):
                    safe_uses.add(test.left)
            uses = {x for x in nodes if name(x) == ix and isinstance(x.ctx, ast.Load)}
            if safe_uses == uses:
                deltas.append((expr.right, period))
    if len(deltas) != 1:
        return source
    offset, period = deltas[0]
    lines = source.encode().splitlines(keepends=True)
    line = lines[offset.lineno - 1]
    replacement = f"({offset.id} % {period})".encode()
    lines[offset.lineno - 1] = line[:offset.col_offset] + replacement + line[offset.end_col_offset:]
    return b"".join(lines).decode()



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


def materialize_program(proposal, sources):
    """Mirror only the public literal-edit protocol. The runner still owns validation and scoring."""
    if "source" in proposal:
        code = proposal["source"]
        return code if isinstance(code, str) and "edits" not in proposal and len(code.encode()) <= 60_000 else None
    parent, edits = proposal.get("parent"), proposal.get("edits")
    if type(parent) is not int or parent not in sources or not isinstance(edits, list) or not 1 <= len(edits) <= 32:
        return None
    code = sources[parent]
    for edit in edits:
        if not isinstance(edit, dict):
            return None
        old, new = edit.get("old"), edit.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str) or code.count(old) != 1:
            return None
        code = code.replace(old, new, 1)
        if len(code.encode()) > 60_000:
            return None
    return code


def same_program(left, right):
    """Formatting and function documentation cannot establish a component ablation."""
    return equivalent(left, right)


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
    if "statements" in plan:
        if "source" in plan or "edits" in plan:
            return None, "invalid_control_plan"
        try:
            control["source"] = statement_control(proposal.get("source"), plan["statements"])
        except ValueError as exc:
            return None, str(exc)
        except (SyntaxError, RecursionError):
            return None, "invalid_statement_syntax"
    elif "source" in plan:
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


def normalize_source(source, spec):
    """Use exactly the same transformations for the proposal, control preview and verifier."""
    interface = spec.get("python_interface", {})
    if not interface.get("numpy") or spec.get("research_profile") == "arc-repair":
        return source, []
    changes = []
    normalized = use_provided_numpy(source)
    if normalized != source:
        changes.append("use_provided_numpy")
    if spec.get("mode") in ("adaptive", "precommit"):
        adjusted = numeric_compatibility(normalized, interface)
        if adjusted != normalized:
            changes.append("numeric_compatibility")
        card = spec.get("idea_card")
        corrected = repeat_last_period(adjusted, card)
        if corrected != adjusted:
            changes.append("repeat_last_period")
        normalized, shapes = repair_shapes(corrected, card, interface)
        changes.extend(shapes)
    return normalized, changes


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
    pair_enabled = ablation and profile in (None, "adaptive", "slice-hypothesis", "repair-feedback")
    if ablation and (not isinstance(card["ablation"], str) or not card["ablation"].strip()):
        raise ValueError("idea_card.ablation must describe the requested control")
    if pair_enabled:
        instructions += (
            " Implement the card's method early enough to leave one probe for its specified control. "
            "In the method proposal include paired_control with edits (literal replacements on that method), "
            "hypothesis and expected (better or worse for the control relative to the method). "
            "For a complete control program, supply source instead of edits in paired_control. "
            "For a block of whole assignments or returns use statements with a list of {function, old, new} "
            "in place of edits. Each sequence of statements must occur exactly once in the named function. "
            "Alternatively set paired_control to {existing_trial: N} if that earlier program is the card's "
            "exact control on this run (0 is the supplied baseline). "
            "The first declaration fixes the comparison. The solver uses the next probe to run that control. "
            "Distinct benchmark winners can be explored within the remaining budget."
        )
        if profile == "slice-hypothesis":
            instructions += (" In paired_control, also provide slice, reason and mase_direction for the "
                             "prospective control versus the method. Use a slice available in the baseline.")
    sweep = (card or {}).get("parameter_sweep")
    if sweep is not None and pair_enabled and profile in (None, "adaptive"):
        instructions += (" The runner will vary the card's parameter after the fixed pair. Assign that name "
                         "once to a numeric literal in solve. Leave one probe per authorized value.")
    variants = []
    sources = {0: spec["baseline_source"]} if isinstance(spec.get("baseline_source"), str) else {}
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
        elif variants:
            action = variants.pop(0)
            record["parameter_sweep"]["trials"].append(i)
        elif i == 1 and "initial_proposal" in spec:
            action = spec["initial_proposal"]
        else:
            action = propose(chat, messages, deadline)
        if "source" in action:
            source, changes = normalize_source(action["source"], spec)
            if changes:
                record.setdefault("program_adaptations", []).extend(
                    {"trial": i, "change": change} for change in changes)
                action = dict(action, source=source)
        observation = observe(
            work, i, {"action": "experiment", "proposal": action}, record, deadline
        )
        if pair_enabled and "error" not in observation:
            current = materialize_program(action, sources)
            if current is not None:
                sources[i] = current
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
                # Resolve a revision against the exact program actually submitted in its ancestry.
                method = dict(action, source=sources.get(i)) if "edits" in action else action
                # Resolving an existing source is still possible on the final probe.
                pending_control, pair_reason = prepare_card_control(method, i, 1, observation)
            if pending_control is not None and profile == "slice-hypothesis":
                slices = observation.get("diagnostics", {}).get("error_slices", {})
                if (not isinstance(plan.get("slice"), str) or plan["slice"] not in slices
                        or not isinstance(plan.get("reason"), str) or not plan["reason"].strip()
                        or plan.get("mase_direction") not in ("lower", "higher")):
                    pending_control, pair_reason = None, "missing_slice_prediction"
                else:
                    pending_control.update({k: plan[k] for k in ("slice", "reason", "mase_direction")})
            if pending_control is not None and i in sources:
                target = materialize_program(pending_control, sources)
                if target is not None:
                    if "source" in pending_control:
                        target, _ = normalize_source(target, spec)
                    prior = next((k for k, code in sources.items() if k < i and code == target), None)
                    if prior is None:
                        prior = next((k for k, code in sources.items() if k < i and same_program(code, target)), None)
                    if same_program(sources[i], target):
                        pending_control, pair_reason = None, "identical_method_control"
                    elif prior is not None:
                        control_trial, pending_control = prior, None
                        basis = "exact_source" if sources[prior] == target else "equivalent_ast"
                        record["reused_control"] = {"trial": prior, "basis": basis}
            if pending_control is not None and i == spec["max_probes"]:
                pending_control, pair_reason = None, "probe_budget_exhausted"
            if control_trial is not None and same_program(sources.get(i), sources.get(control_trial)):
                control_trial, pair_reason = None, "identical_method_control"
        if ablation:
            record["card_progress"] = {"method_trial": method_trial, "control_trial": control_trial,
                                       "reason": pair_reason}
        if (sweep is not None and profile in (None, "adaptive") and method_trial in sources
                and control_trial in sources and "parameter_sweep" not in record):
            try:
                variants = planned_variants(sweep, sources[method_trial], method_trial, spec["max_probes"] - i)
                if any(same_program(v["source"], code) for v in variants for code in sources.values()):
                    raise ValueError("duplicate_sweep_program")
                record["parameter_sweep"] = {"name": sweep["name"], "values": sweep["values"],
                                             "method_trial": method_trial, "trials": []}
            except (ValueError, SyntaxError, RecursionError, OverflowError) as exc:
                variants = []
                record["parameter_sweep"] = {"status": "unavailable", "reason": str(exc)[:120]}
        checkpoint(work, spec, record)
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
        answer = None
        record["recovery"] = {"strategy": "measured_development_conclusion", "cause": type(exc).__name__}
    # Free text can carry scores from another split. Only publish this run's measurements.
    measured = {s["index"]: s["score"] for s in observation["development"] if "score" in s}
    winner = observation["winner"]
    failures = sum("error" in row for row in observation["development"])
    summary = {"split": "development", "metric": spec["metric"], "direction": spec["direction"],
               "selected": winner, "score": measured[winner], "baseline_score": measured[0],
               "failed_trials": failures}
    if answer is not None:
        record["planner_summary"] = {"status": "unverified", "conclusion": answer["conclusion"],
                                     "limitation": answer["limitation"]}
    finish = {
        "action": "finish",
        "selected": observation["winner"],
        "conclusion": (f"Development selected program {winner} with {spec['metric']} {measured[winner]:.8g}. "
                       f"The baseline scored {measured[0]:.8g}."),
        "limitation": (f"Selection uses only development data. Failed trials: {failures}. "
                       "The independent evaluator scores holdout after selection."),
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
    handoff["development_summary"] = summary
    handoff["experiment_comparisons"] = compare_experiments(record["trials"], observation["development"], spec["direction"])
    if card is not None:
        handoff["idea_card"] = card
    if card_result is not None:
        handoff["card_ablation"] = card_result
        if profile == "slice-hypothesis" and card_result["status"] == "measured":
            obs = record["trials"][control_trial-1] if control_trial else None
            if obs and obs["action"]["proposal"].get("parent") == method_trial and "slice_result" in obs["observation"]:
                handoff["control_slice"] = dict(obs["observation"]["slice_result"], comparison="control_vs_method")
    if "parameter_sweep" in record:
        audit = dict(record["parameter_sweep"])
        if "trials" in audit:
            audit["scores"] = [measured.get(n) for n in audit["trials"]]
            audit["status"] = "measured" if len(audit["trials"]) == len(audit["values"]) and None not in audit["scores"] else "incomplete"
        handoff["parameter_sweep"] = audit
    return i + 1, finish, handoff
