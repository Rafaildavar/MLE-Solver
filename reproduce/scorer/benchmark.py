"""Unmodified handoff check extracted from benchmark.py."""
import json
import math
from tasks import sha


def verify_tabular_handoff(work, answer, model):
    handoff = json.loads((work / "handoff.json").read_text())
    if (handoff["model"], handoff["task_kind"], handoff["recipe"], handoff["submission"]) != (
        model, "tabular", "recipe.json", "submission.csv"
    ):
        raise ValueError("Handoff does not identify this model, task and its tabular artifacts")
    recipe = json.loads((work / "recipe.json").read_text())
    if not isinstance(recipe, dict) or recipe != handoff["selected"] or recipe != answer["selected"]:
        raise ValueError("Selected recipe differs across action, handoff and recipe.json")
    score = handoff["development_score"]
    if type(score) not in (int, float) or not math.isfinite(score) or score != answer["development_score"]:
        raise ValueError("Development score differs across action and handoff or is invalid")
    if sha(work / "submission.csv") != handoff["submission_sha256"]:
        raise ValueError("submission.csv SHA-256 differs from handoff")
    recovery = handoff.get("recovery")
    return {"completion": "recovered" if recovery else "normal", "recovery": recovery}
