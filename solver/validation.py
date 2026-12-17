"""Prediction reuse confined to one fit/dev pair, and replayable dev-only outputs."""
import hashlib
import time

import numpy as np


class DevelopmentFits:
    """One cache per Table, with no route from here into table.submit or refit."""
    def __init__(self, table):
        self.table = table
        self.cache = {}
        self.fits = 0
        self.hits = 0

    def predict(self, recipe):
        """Return predictions and a conservative refit cost, even on a cache hit."""
        if recipe["family"] == "blend":
            (left, t1), (right, t2) = map(self.predict, recipe["members"])
            weight = recipe.get("weight", .5)
            return left * weight + right * (1 - weight), t1 + t2
        key = self.table.recipe_key(recipe)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        start = time.monotonic()
        self.fits += 1
        table = self.table
        vector = table.predict(recipe, table.fit, table.dev[table.cols])
        result = vector, time.monotonic() - start
        # The arrays belong to this validation call. Callers create fresh blends.
        self.cache[key] = result
        return result


def selection_prediction(recipe, trials, predictions):
    """Use exact trial identities and arithmetic, including a dev-optimized blend."""
    for trial in trials:
        if trial["recipe"] == recipe and "score" in trial:
            return predictions[trial["id"]]
    if recipe["family"] != "blend":
        raise ValueError("Selected recipe has no measured prediction")
    a, b = [selection_prediction(r, trials, predictions) for r in recipe["members"]]
    weight = recipe.get("weight", .5)
    return weight * a + (1 - weight) * b


def save_predictions(table, trials, recipe, predictions):
    vectors = {f"t{i}": value for i, value in predictions.items()}
    vectors["selected"] = selection_prediction(recipe, trials, predictions)
    if sum(v.nbytes for v in vectors.values()) > 64 * 1024 * 1024:
        return {"status": "unavailable", "reason": "prediction_size_limit"}
    work = table.work
    temp = work / "development.partial"
    with temp.open("wb") as stream:
        np.savez(stream, **vectors)
    path = work / "development.npz"
    temp.replace(path)
    return dict(status="saved", path=path.name, rows=len(table.dev), order="dev.csv",
                dev_sha256=hashlib.sha256((work / "dev.csv").read_bytes()).hexdigest(),
                trial_ids=sorted(predictions), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rescore(table, record, handoff):
    from evidence import read, require, sha

    work = table.work
    archive = handoff["development_predictions"]
    if archive["status"] != "saved":
        return {"status": "unavailable", "reason": archive["reason"]}
    path = work / "development.npz"
    valid = [t for t in record["trials"] if "score" in t]
    ids = [t["id"] for t in valid]
    require(archive["path"] == path.name and archive["rows"] == len(table.dev)
            and archive["dev_sha256"] == sha(work / "dev.csv") and archive["order"] == "dev.csv"
            and archive["trial_ids"] == ids and archive["sha256"] == sha(path), "validation archive")
    with np.load(path, allow_pickle=False) as data:
        require(sorted(data.files) == sorted(["selected", *[f"t{i}" for i in ids]]), "prediction inventory")
        arrays = {key: data[key] for key in data.files}
    for v in arrays.values():
        require(v.shape == (len(table.dev),) and v.dtype.kind in "fiu" and np.isfinite(v).all(), "prediction shape")
        require(not table.binary or (v.min() >= 0 and v.max() <= 1), "probabilities")
    by_id = {i: arrays[f"t{i}"] for i in ids}
    y = table.dev[table.target]
    for trial in valid:
        table.validate(trial["recipe"])
        score = table.score(y, by_id[trial["id"]])
        require(abs(score - trial["score"]) <= 1e-12 * max(1, abs(score)), "dev score " + str(trial["id"]))
    remaining = record["selection_remaining_s"]
    require(0 < remaining <= table.spec.get("budget_s", 240), "selection budget")
    chosen, _, audit = table.select_submission(valid, by_id, remaining)
    original = record["ensemble_selection"]
    require(audit == {k: v for k, v in original.items() if k not in ("refit_failures", "refit_fallback")},
            "replayed selection")
    order = [chosen] + [t["recipe"] for t in sorted(valid, key=lambda t: t["score"], reverse=table.binary)
                        if t["recipe"] != chosen]
    failures = original.get("refit_failures", [])
    require(len(failures) < len(order) and [r["recipe"] for r in failures] == order[:len(failures)],
            "refit fallback order")
    selected = table.validate(handoff["selected"])
    require(order[len(failures)] == selected, "selected recipe after refit")
    expected = selection_prediction(selected, valid, by_id)
    require(np.array_equal(expected, arrays["selected"]), "selected dev vector")
    score = table.score(y, expected)
    require(abs(score - handoff["development_score"]) <= 1e-12 * max(1, abs(score)), "selected dev score")
    pair = handoff.get("card_comparison") or {}
    if pair.get("gain_interval", {}).get("predictions"):
        prev = read(work / "card_predictions.json")
        for role in ("control", "method"):
            require(np.array_equal(by_id[pair[role + "_trial"]], prev[role]), role + " prediction agreement")
    return {"status": "recomputed", "trials": len(ids), "rows": len(table.dev), "selected_score": score,
            "selection_replayed": True, "refit_failures_reported": len(failures)}
