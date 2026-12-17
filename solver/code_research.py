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
