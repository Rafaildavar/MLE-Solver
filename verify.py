"""Verify the publication and recompute the headline results using only Python."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "research" / "v5.1"
ARMS = ("base", "final")
MEASURED = {"better", "tie", "worse"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def rows(name, size):
    with (STUDY / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    require(len(data) == size, f"{name}: expected {size} rows, found {len(data)}")
    return data


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def key(row):
    return row["arm"], row["name"]


def check_files():
    manifest = ROOT / "research" / "SHA256SUMS"
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        want, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and name not in seen, f"Bad manifest entry: {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == want, f"SHA-256 mismatch: {name}")
        seen.add(name)
    for name in ("research/v5.1/paired.csv", "solver/run.py", "reproduce/expected.json", "verify.py"):
        require(name in seen, f"Missing manifest entry: {name}")
    snapshots = load("research/snapshots.json")
    require(len(snapshots) == len({s["commit"] for s in snapshots}) == 18, "Source snapshots")
    for arm, source in load("reproduce/sources.json").items():
        stage = snapshots[-2 if arm == "base" else -1]
        require(source["commit"] == stage["commit"], f"Wrong revision: {arm}")
        for module, digest in source["modules"].items():
            require(stage["modules"][module] == digest, f"Snapshot mismatch: {module}")
            if arm == "final":
                actual = hashlib.sha256((ROOT / "solver" / module).read_bytes()).hexdigest()
                require(digest == actual, f"Solver mismatch: {module}")
    print(f"Files         {len(seen)} SHA-256 checks passed, 18 source snapshots indexed")


def check_gain(row, old, new, result=None):
    """Orient every change so that positive always means better."""
    label = row.get("name", row.get("change"))
    if not row[old] or not row[new]:
        require(not row["gain"] and result and row[result] in {"unmeasured", "interrupted"},
                f"Missing score counted as an effect: {label}")
        return
    sign = {"max": 1, "min": -1}[row["direction"]]
    gain = sign * (float(row[new]) - float(row[old]))
    require(math.isclose(float(row["gain"]), gain, rel_tol=1e-10, abs_tol=1e-12), f"Gain: {label}")
    if result:
        expected = "better" if gain > 0 else "worse" if gain < 0 else "tie"
        require(expected == row[result], f"Outcome: {label}")


def check_versions():
    episodes = rows("all-episodes", 5521)
    require(len({(r["series"], *key(r)) for r in episodes}) == len(episodes), "Duplicate episode")
    runs = {key(r): r for r in rows("primary-runs", 776)}
    main = [r for r in episodes if r["comparison_main"] == "True"]
    require(len(main) == len(runs) == 776 and set(map(key, main)) == runs.keys(), "Main run index")
    for row in main:
        require(row.items() <= runs[key(row)].items(), f"Episode mismatch: {key(row)}")
    repeat = rows("repeat", 776)
    require(set(map(key, repeat)) == runs.keys() and all(r["matched"] == "True" for r in repeat),
            "Historical replay mismatch")
    pairs = rows("paired", 600)
    primary = {r["name"]: r for r in pairs if r["primary"] == "True"}
    require(len(primary) == 388, "Main paired inputs")
    fixed = ("input_sha256", "split_sha256", "fixture_sha256", "seed", "budget_s", "model")
    for name, row in primary.items():
        a, b = [runs[(arm, name)] for arm in ARMS]
        require(all(a[k] and a[k] == b[k] for k in fixed), f"Unequal conditions: {name}")
        for side, run in (("before", a), ("after", b)):
            require(row[side] == run["holdout"] and row[side + "_status"] == run["status"]
                    and row["valid_input"] == run["valid_input"], f"Run mismatch: {side}/{name}")
        check_gain(row, "before", "after", "outcome")
    valid = [r for r in primary.values() if r["valid_input"] == "True"]
    require(len(valid) == 383 and all(r["after_status"] == "ok" for r in valid), "Valid completions")
    require(sum(r["before_status"] == "ok" for r in valid) == 375, "Control completions")
    require(all(r["after_status"] == "error" for r in primary.values() if r not in valid),
            "Invalid partitions")
    counts = Counter(r["outcome"] for r in valid)
    require(counts == dict(better=216, tie=147, worse=12, unmeasured=8), f"Version scores: {counts}")
    synthetic = [r for r in valid if r["group"] in {f"Q{k}" for k in range(1, 9)}]
    require(Counter(r["outcome"] for r in synthetic) == dict(better=126, tie=2), "Q1-Q8")
    print("Versions      375 → 383 of 383 valid runs, 5 invalid inputs rejected by v5.1")
    print("Holdout       216 better · 147 equal · 12 worse · 8 recovered without a baseline score")
    balanced = rows("balanced-paired", 388)
    require({r["name"] for r in balanced} == primary.keys(), "Timing panel")
    require(Counter(r["phase"] for r in balanced) == dict(common=375, recovered=8, invalid=5),
            "Timing phases")
    seconds = [sum(float(r[a + "_s"]) for r in balanced if r["phase"] != "invalid") for a in ARMS]
    require([round(t, 2) for t in seconds] == [686.71, 694.13], "Sequential time")
    for field, expected in (("trials", [2066, 2653]), ("requests", [753, 757])):
        totals = [sum(int(runs[arm, r["name"]][field]) for r in valid) for arm in ARMS]
        require(totals == expected, f"Cost: {field}")
    print(f"Time          {seconds[0]:.2f} → {seconds[1]:.2f} s before external scoring")
    return runs


def check_cards():
    main = [r for r in rows("card-results", 372) if r["primary"] == "True"
            and r["comparison_eligible"] == "True" and r["arm"] in ARMS]
    cards = {key(r): r for r in main}
    require(len(main) == len(cards) == 160, "Card count")
    require({k[1] for k in cards if k[0] == "base"} == {k[1] for k in cards if k[0] == "final"},
            "Card panel mismatch")
    for r in main:
        check_gain(r, "control_value", "method_value", "assessment")
        missing = [k for k in ("method", "control") if not r[k + "_value"]]
        require(missing == json.loads(r["missing"]) and (not missing) == (r["comparison_complete"] == "True"),
                f"Pair completeness: {key(r)}")
    complete = [r for r in main if r["comparison_complete"] == "True"]
    expected = {"tabular": (25, 23, 23), "search": (21, 15, 21), "research": (9, 9, 9),
                "code-research": (25, 9, 21)}
    for kind, counts in expected.items():
        total = sum(r["kind"] == kind and r["arm"] == "base" for r in main)
        done = [sum(r["kind"] == kind and r["arm"] == a for r in complete) for a in ARMS]
        require((total, *done) == counts, f"Coverage: {kind}")
    names = [{r["name"] for r in complete if r["arm"] == a} for a in ARMS]
    require(names[0] < names[1] and [len(s) for s in names] == [56, 74], "New completions")
    final = [r for r in complete if r["arm"] == "final"]
    require(Counter(r["assessment"] for r in final) == dict(better=35, tie=1, worse=38), "Pair scores")
    require(sum(r["selected_role"] == "other" for r in final) == 22, "Third selection")
    require(Counter(k for r in main if r["arm"] == "final" for k in json.loads(r["missing"]))
            == dict(method=2, control=4), "Missing pair members")
    distinct = [r for r in rows("distinct-pairs", 166) if r["outcome"] in MEASURED]
    require(set(map(key, distinct)) == set(map(key, complete)), "Distinct pair index")
    for r in distinct:
        require(r["outcome"] == cards[key(r)]["assessment"], f"Distinct outcome: {key(r)}")
    groups = [{(r["data"], r["ordered"]) for r in distinct if r["arm"] == arm} for arm in ARMS]
    require(groups[0] < groups[1] and [len(g) for g in groups] == [42, 44], "Distinct comparisons")
    new = {r["name"]: r["outcome"] for r in distinct if (r["data"], r["ordered"]) not in groups[0]}
    require(new == {"shape-phase": "worse", "shape-smooth": "worse"}, "New comparisons")
    print("Cards         56 → 74 of 80 complete, 42 → 44 distinct pairs")
    print("Method        35 better · 1 equal · 38 worse · 6 incomplete")
    return cards


def check_scope():
    for row in rows("changes", 20):
        check_gain(row, "control_value", "treatment_value")
    field = defaultdict(list)
    for row in rows("field-paired", 25):
        check_gain(row, "before", "after", "outcome")
        # Express improvement in multiples of the pre-specified transfer threshold.
        value = float(row["gain"]) / .005 if row["metric"] == "auc" else float(row["relative"]) / .02
        field[row["group"]].append(value)
    require(len(field) == 7 and all(mean(v) < 1 for v in field.values()), "Transfer wins")
    require({k for k, v in field.items() if mean(v) <= -1} == {"lincoln", "taxi", "sea"},
            "Transfer losses")
    slices = [r for r in rows("replay-slices", 388) if r["valid_input"] == "True"]
    require(Counter(r["category"] for r in slices)
            == dict(same_with_text=284, empty_or_failure=63, order_or_count=36), "Replay groups")
    same = [r for r in slices if r["category"] == "same_with_text" and r["same_queries"] == "True"]
    clean = [r for r in same if r["base_errors"] == r["final_errors"] == "0"]
    require(len(same) == 35 and len(clean) == 14 and all(r["outcome"] == "tie" for r in clean),
            "No-error identical request subset")
    removals = rows("removal", 5335)
    summaries = rows("removal-summary", 485)
    require(len({(r["name"], r["cut"]) for r in removals}) == 5335
            and Counter(r["name"] for r in removals) == {r["name"]: 11 for r in summaries},
            "Recipe removal grid")
    rows("index-pairs", 160)
    rows("index-versions", 627)
    print("Transfer      0 of 7 sources met the gain threshold, 3 crossed the loss threshold")


def check_replay(runs, cards):
    expected = load("reproduce/expected.json")
    replay = rows("recheck", 278)
    require(len(expected) == 139 and set(map(key, replay)) == {(a, n) for n in expected for a in ARMS},
            "Publication replay index")
    for row in replay:
        item = key(row)
        arm, name = item
        ref = expected[name][arm]
        run = runs[item]
        require(row["matched"] == "True" and row["status"] == ref["status"] == run["status"]
                and row["valid_input"] == str(expected[name]["valid"]) == run["valid_input"],
                f"Replay outcome: {item}")
        if row["status"] != "ok":
            require(row["expected_rejection"] == ref["error"] and not row["score"]
                    and row["valid_input"] == "False" and arm == "final", f"Rejection: {item}")
            continue
        require(row["archive_identical"] == row["replay_identical"] == "True"
                and ref["submission_sha256"] == run["submission_or_decision_sha256"]
                and json.loads(row["selected"]) == ref["selected"]
                and row["metric"] == run["metric"]
                and math.isclose(float(row["score"]), ref["holdout"], abs_tol=1e-6)
                and ref["holdout"] == float(run["holdout"]), f"Replayed prediction: {item}")
        if "method" in ref:
            for role in ("method", "control"):
                require(math.isclose(float(row[role]), ref[role], abs_tol=1e-6)
                        and ref[role] == float(cards[item][role + "_value"]), f"{item}: {role}")
    require(sum(r["valid_input"] == "True" for r in replay) == 268
            and sum(r["status"] == "ok" for r in replay) == 273, "Replayed inputs")
    print("Replay log    278 matching outcomes, including 5 expected rejections")


def main():
    check_files()
    runs = check_versions()
    cards = check_cards()
    check_scope()
    check_replay(runs, cards)
    print("OK. Checked published records only. Use reproduce/offline.py to refit models.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as err:
        sys.exit(f"Verification failed: {err}")
