"""Static operations for numerical programs. Never import or execute a proposed source."""
import ast
import textwrap


def _replace(source, node, value):
    """AST columns count UTF-8 bytes."""
    lines = source.encode().splitlines(keepends=True)
    prefix = b"".join(lines[:node.lineno-1]) + lines[node.lineno-1][:node.col_offset]
    suffix = lines[node.end_lineno-1][node.end_col_offset:] + b"".join(lines[node.end_lineno:])
    return (prefix + value.encode() + suffix).decode()


def equivalent(left, right):
    """The numerical interface exposes neither docstrings nor source introspection."""
    def tree(text):
        module = ast.parse(text)
        for node in ast.walk(module):
            if isinstance(node, ast.FunctionDef) and len(node.body) > 1 and ast.get_docstring(node) is not None:
                node.body.pop(0)
        return ast.dump(module)
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    try:
        return tree(left) == tree(right)
    except (SyntaxError, ValueError, RecursionError):
        return False


def statement_control(source, edits):
    """Resolve complete, contiguous statement blocks in one named function, without fuzzy matching."""
    if not isinstance(source, str) or not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError("invalid_statement_plan")
    for edit in edits:
        if (not isinstance(edit, dict) or set(edit) != {"function", "old", "new"}
                or not all(isinstance(s, str) and s.strip() and len(s.encode()) <= 60_000 for s in edit.values())):
            raise ValueError("invalid_statement_plan")
        fn = [f for f in ast.parse(source).body
              if isinstance(f, ast.FunctionDef) and f.name == edit["function"]]
        if len(fn) != 1 or any(isinstance(n, ast.FunctionDef) and n is not fn[0] for n in ast.walk(fn[0])):
            raise ValueError("ambiguous_function")
        old, new = (textwrap.dedent(edit[k]).strip() for k in ("old", "new"))
        prev, after = ast.parse(old).body, ast.parse(new).body
        if not prev or not after or not all(isinstance(n, (ast.Assign, ast.AugAssign, ast.Return))
                                            for n in prev + after):
            raise ValueError("invalid_statement_plan")
        target = list(map(ast.dump, prev))
        matches = []
        for parent in ast.walk(fn[0]):
            for _, block in ast.iter_fields(parent):
                if not isinstance(block, list) or not block or not isinstance(block[0], ast.stmt):
                    continue
                actual = list(map(ast.dump, block))
                for i in range(len(actual) - len(prev) + 1):
                    if actual[i:i+len(prev)] == target:
                        matches.append((block[i], block[i+len(prev)-1]))
        if len(matches) != 1:
            raise ValueError("ambiguous_statements" if matches else "statements_not_found")
        start, end = matches[0]
        lines = source.splitlines(keepends=True)
        indent = lines[start.lineno-1][:start.col_offset]
        tail = lines[end.end_lineno-1].encode()[end.end_col_offset:].strip()
        if indent.strip() or tail or start.col_offset != end.col_offset:
            raise ValueError("statement_boundaries")
        replacement = textwrap.indent(new, indent) + ("\n" if lines[end.end_lineno-1].endswith("\n") else "")
        source = "".join(lines[:start.lineno-1] + [replacement] + lines[end.end_lineno:])
        if len(source.encode()) > 60_000:
            raise ValueError("oversized_control")
        ast.parse(source)
    return source


def planned_variants(plan, source, trial, remaining):
    """Use only the slot count and values already authorized on the selected card."""
    if not isinstance(plan, dict) or not isinstance(source, str):
        raise ValueError("invalid_parameter_sweep")
    key, values = plan.get("name"), plan.get("values")
    if (set(plan) != {"name", "values", "hypothesis", "expected"}
            or not isinstance(key, str) or not key.isidentifier() or not isinstance(values, list)
            or not 1 <= len(values) <= remaining
            or not all(type(v) in (float, int) and -1e308 <= v <= 1e308 for v in values)
            or len(set(values)) != len(values) or plan.get("expected") not in ("better", "worse")
            or not isinstance(plan.get("hypothesis"), str) or not plan["hypothesis"].strip()):
        raise ValueError("invalid_parameter_sweep")
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve"]
    if len(functions) != 1:
        raise ValueError("unknown_parameter")
    fn = functions[0]
    stores = [node for node in ast.walk(fn) if (
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == key
        or isinstance(node, ast.arg) and node.arg == key
        or isinstance(node, ast.FunctionDef) and node.name == key)]
    matches = [node for node in fn.body if isinstance(node, ast.Assign) and node.targets == stores]
    if len(stores) != 1 or len(matches) != 1:
        raise ValueError("ambiguous_parameter")
    val = matches[0].value
    if (not isinstance(val, ast.Constant) or type(val.value) not in (int, float)
            or not -1e308 <= val.value <= 1e308 or val.value in values):
        raise ValueError("invalid_parameter_literal")
    return [dict(parent=trial, kind="revision", hypothesis=plan["hypothesis"], expected=plan["expected"],
                 evidence=f"Card parameter sweep: set {key} to {v} on method {trial}.",
                 source=_replace(source, val, repr(v))) for v in values]


def _name(node):
    return node.id if isinstance(node, ast.Name) else None


def _np_call(node, attr):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and _name(node.func.value) == "np" and node.func.attr == attr)


def _same(node, expr):
    return ast.dump(node) == ast.dump(ast.parse(expr, mode="eval").body)


def _broadcast(fn, stores):
    """A phase vector, overwritten by a scalar mean and subsequently indexed."""
    matches = []
    for i, stmt in enumerate(fn.body[:-1]):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        dest, init = _name(stmt.targets[0]), stmt.value
        if (not dest or stores.count(dest) != 2 or not _np_call(init, "full")
                or len(init.args) != 2 or init.keywords or not _name(init.args[0])):
            continue
        period, fill = _name(init.args[0]), init.args[1]
        if (stores.count(period) != 1 or not (isinstance(fill, ast.Constant) and type(fill.value) is float
                or _same(fill, "float('nan')"))):
            continue
        nxt = fn.body[i+1]
        if isinstance(nxt, ast.If) and len(nxt.body) == 1 and not nxt.orelse:
            test = nxt.test
            if (not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.GtE)
                    or _name(test.comparators[0]) != period):
                continue
            nxt = nxt.body[0]
        if not (isinstance(nxt, ast.Assign) and len(nxt.targets) == 1 and _name(nxt.targets[0]) == dest
                and _np_call(nxt.value, "mean") and len(nxt.value.args) == 1 and not nxt.value.keywords):
            continue
        arg = nxt.value.args[0]
        if not (isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Slice)
                and not arg.slice.lower and not arg.slice.step and _name(arg.slice.upper) == period):
            continue
        if any(isinstance(node, ast.Subscript) and _name(node.value) == dest
               and isinstance(node.ctx, ast.Store) and node.lineno > nxt.lineno for node in ast.walk(fn)):
            matches.append((nxt.targets[0], dest + "[:]"))
    return matches


def _trend(fn, stores):
    """For an even window padded by w/2 on both ends, valid convolution has n+1 outputs."""
    assigned, matches = {}, []
    for stmt in fn.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        key = _name(stmt.targets[0])
        if not key or stores.count(key) != 1:
            continue
        val = stmt.value
        assigned[key] = val
        if not (isinstance(val, ast.Subscript) and _np_call(val.value, "convolve")
                and len(val.value.args) == 2 and isinstance(val.slice, ast.Slice)):
            continue
        padded, weights = [_name(arg) for arg in val.value.args]
        half = _name(val.slice.lower)
        stop = val.slice.upper
        if (not padded or not weights or not half or not isinstance(stop, ast.BinOp)
                or not isinstance(stop.op, ast.Add) or _name(stop.left) != half or not _name(stop.right)
                or val.slice.step or not _same(val.value, f"np.convolve({padded}, {weights}, mode='valid')")):
            continue
        size = _name(stop.right)
        if not all(name in assigned for name in (size, padded, weights, half)):
            continue
        pad, div = assigned[padded], assigned[half]
        if not (_np_call(pad, "pad") and len(pad.args) == 2 and _name(pad.args[0])
                and isinstance(div, ast.BinOp) and _name(div.left)):
            continue
        x, width = _name(pad.args[0]), _name(div.left)
        w = assigned.get(width)
        if (stores.count(x) == 1 and x in assigned and _np_call(assigned[x], "asarray")
                and isinstance(w, ast.BinOp) and isinstance(w.op, ast.Mult) and _same(w.left, "2")
                and _same(div, f"{width} // 2") and _same(assigned[size], f"len({x})")
                and _same(pad, f"np.pad({x}, ({half}, {half}), mode='edge')")
                and _same(assigned[weights], f"np.ones({width}) / {width}")):
            matches.append((val.slice, ":" + size))
    return matches


def repair_shapes(source, card, interface):
    plan = (card or {}).get("shape_contract")
    if not isinstance(source, str) or not isinstance(plan, dict):
        return source, []
    changes = []
    for label, check, expected, operations in (
            ("broadcast_mean", _broadcast, True, {"full", "mean"}),
            ("padded_trend", _trend, "left", {"asarray", "pad", "ones", "convolve"})):
        if (type(plan.get(label)) is not type(expected) or plan.get(label) != expected
                or not operations <= set(interface.get("numpy", []))):
            continue
        try:
            tree = ast.parse(source)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "solve":
                continue
            fn = tree.body[0]
            nodes = list(ast.walk(fn))
            if any(isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) and n is not fn for n in nodes):
                continue
            stores = [_name(n) for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            stores.extend(n.arg for n in nodes if isinstance(n, ast.arg))
            if set(stores) & {"np", "len", "float"}:
                continue
            matches = check(fn, stores)
            if len(matches) == 1:
                result = _replace(source, *matches[0])
                ast.parse(result)
                source = result
                changes.append(label)
        except (ValueError, RecursionError, SyntaxError):
            continue
    return source, changes
