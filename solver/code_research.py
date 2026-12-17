"""Four model-authored experiments, with either live feedback or a precommitted batch."""

import json


def message(obj, role="user"):
    return {
        "role": role,
        "content": json.dumps(obj, ensure_ascii=False, allow_nan=False),
    }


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
        if i == 1 and "initial_proposal" in spec:
            action = spec["initial_proposal"]
        else:
            action = propose(chat, messages, deadline)
        observation = observe(
            work, i, {"action": "experiment", "proposal": action}, record, deadline
        )
        messages.extend([message(action, "assistant"), message(observation)])
    messages.append(
        message(
            {
                "action": "conclude",
                "request": "Return {conclusion, limitation} based on the observed development results. No more proposals.",
            }
        )
    )
    answer = propose(chat, messages, deadline)
    if not all(
        isinstance(answer.get(k), str) and answer[k].strip()
        for k in ("conclusion", "limitation")
    ):
        raise ValueError("Missing research conclusion or limitation")
    finish = {
        "action": "finish",
        "selected": observation["winner"],
        "conclusion": answer["conclusion"],
        "limitation": answer["limitation"],
    }
    return i + 1, finish, {k: v for k, v in finish.items() if k != "action"}
