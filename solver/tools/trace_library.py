"""Build a local development-only archive from externally pinned solver workspaces."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence

_ORIGINS = ("recorded", "recorded_prefix", "recorded_candidates", "controlled", "live")
_METRICS = {"auc", "accuracy", "mean_return", "mean_path_fraction", "mae", "rmse", "RMSE",
            "mase", "OWA", "1 - AUC", "classification error (1 - accuracy)", "packing_excess_sum", "reward_mae"}
_CONFIG = {
    "learner": {"centroid", "knn3", "knn7", "rbf1", "rbf8"}, "view": {"pixels", "gradient"},
    "cold": {"bang_bang", "fixed_setpoint", "pid", "pid_water"},
    "warm": {"bang_bang", "fixed_setpoint", "pid", "pid_water"},
    "extension": {"both-ends", "forward", "rotate"},
    "neighbor": {"shuffled", "fewest-onward", "most-onward"},
}
_NUMERIC = {"n_neighbors", "p", "force", "coast_speed", "level_span", "trend_weeks", "annual_weight"}


def _stamp(value):
    """The trusted timestamp refers to when the final trace became available."""
    stamp = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    if stamp.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        raise ValueError("Expected UTC timestamp with second precision")
    return stamp


def _family(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", value):
        raise ValueError("Expected a stable original problem family identifier")
    return value


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _config(config):
    """Only keep bounded catalog fields. Unknown keys and free text are never copied."""
    out = {}
    for k, v in config.items():
        if k in _CONFIG and isinstance(v, str) and v in _CONFIG[k]:
            out[k] = v
        if k in _NUMERIC and type(v) in (float, int) and math.isfinite(v) and abs(v) <= 1e6:
            out[k] = v
        if k == "blocks" and isinstance(v, list) and len(v) <= 4 and all(type(i) is int and 1 <= i <= 4 for i in v):
            out[k] = list(v)
    return out


def _pin(path, expected):
    if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected) or evidence.sha(path) != expected:
        raise ValueError("Missing or mismatched independent SHA-256")


def extract(work, *, expected, family, available_at, origin):
    """No scorer output, raw rows, predictions, diagnostic strings, prompts or model prose."""
    _stamp(available_at)
    _family(family)
    if origin not in _ORIGINS:
        raise ValueError("Unknown trace origin")
    _pin(work / "evidence.json", expected)
    try:
        check = evidence.verify(work, expected, check_dev=True)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Invalid evidence structure in trace source") from exc
    spec, rec, hand = [evidence.read(work / p) for p in ("task.json", "solver_record.json", "handoff.json")]
    kind = spec["kind"]
    metric = spec.get("metric", spec.get("loss"))
    if metric not in _METRICS:
        raise ValueError("No approved metric for this trace")
    direction = spec.get("direction", "max" if metric == "auc" else "min")
    if direction not in ("min", "max"):
        raise ValueError("Unknown direction")
    trials = rec["trials"]
    rows = []
    selected = hand["selected"]
    if kind == "tabular":
        from tabular import Table
        if check["all_dev"]["status"] != "recomputed":
            raise ValueError("Tabular traces require reproducible dev scores")
        table = Table(work, spec)
        selected = table.validate(selected)
        for t in trials:
            item = {"step": t["id"], "status": "error"}
            if "score" in t:
                item.update(status="ok", recipe=table.validate(t["recipe"]), value=t["score"])
            rows.append(item)
    elif kind in ("research", "search"):
        candidates = list(spec["candidates"])
        selected = candidates.index(selected)
        for i, t in enumerate(trials, 1):
            a, o = t["action"], t["observation"]
            item = {"step": i, "option": candidates.index(a["candidate"]), "status": "ok"}
            if kind == "research":
                item.update(level=a["level"], value=o["loss"])
            else:
                item.update(config=_config(spec["candidates"][a["candidate"]]), value=o["value"])
                if spec.get("search_profile", "direct") != "direct" and "comparison" in o:
                    comparison = o["comparison"]
                    if (a["hypothesis"]["expected"] not in ("better", "worse")
                            or comparison["outcome"] not in ("better", "worse", "tie")
                            or type(comparison["dev_gain"]) not in (float, int)
                            or not math.isfinite(comparison["dev_gain"])):
                        raise ValueError("Invalid comparison")
                    item.update(parent=candidates.index(comparison["parent"]), expected=a["hypothesis"]["expected"],
                                gain=comparison["dev_gain"], outcome=comparison["outcome"])
            rows.append(item)
    elif kind == "code-research" and metric == "OWA":
        for t in trials[-1]["observation"]["development"]:
            item = {"step": t["index"], "status": "error"}
            if "score" in t:
                item.update(status="ok", value=t["score"], program_sha256=evidence.sha(work / f"program-{t['index']}.py"))
            rows.append(item)
    else:
        raise ValueError("Unsupported task kind")
    # Keep one stable identity per observed trajectory regardless of planner delay, host or run ID.
    identity = dict(family=family, kind=kind, metric=metric, direction=direction, steps=rows, selected=selected)
    if kind != "research":
        identity["selected_value"] = (hand["development_summary"]["score"] if kind == "code-research"
                                      else hand["development_score"])
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in
           [r["value"] for r in rows if "value" in r] + [identity.get("selected_value", 0)]):
        raise ValueError("Invalid measurement")
    if any(type(r["step"]) is not int for r in rows) or kind != "tabular" and type(selected) is not int:
        raise ValueError("Invalid step index")
    return dict(identity, version=1, split="development", trace_id=_key(identity), available_at=available_at,
                origin=origin, evidence_sha256=expected, model_sha256=_key(rec["model"]),
                elapsed_s=rec["elapsed_s"], planner_requests=hand["planner_usage"]["requests"])


def build(manifest, expected, output):
    """The caller pins the family, time, provenance and external evidence digest of every input."""
    _pin(manifest, expected)
    entries = evidence.read(manifest)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty manifest")
    unique, sources = {}, {}
    for entry in entries:
        work = (manifest.parent / entry["workspace"]).resolve()
        options = {k: entry[k] for k in ("expected", "family", "available_at", "origin")}
        if options["expected"] in sources:
            if sources[options["expected"]] != options:
                raise ValueError("Conflicting provenance for one workspace")
        sources[options["expected"]] = options
        row = extract(work, **options)
        key = row["trace_id"]
        if key not in unique or (row["available_at"], row["evidence_sha256"]) < (
                unique[key]["available_at"], unique[key]["evidence_sha256"]):
            unique[key] = row
    lines = [json.dumps(unique[k], allow_nan=False, sort_keys=True) for k in sorted(unique)]
    with output.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return {"read": len(entries), "unique": len(unique), "sha256": evidence.sha(output)}


def select(path, expected, *, before, exclude, origin=None):
    """Use only a pinned library produced by build. Exclude all revisions of the current problem."""
    cutoff = _stamp(before)
    families = {_family(x) for x in exclude}
    if not families or isinstance(exclude, str):
        raise ValueError("Exclude at least the current problem family")
    if origin is not None and origin not in _ORIGINS:
        raise ValueError("Unknown trace origin")
    _pin(path, expected)
    result = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "development" or row["version"] != 1 or row["trace_id"] in seen:
                raise ValueError("Invalid or duplicate trace")
            seen.add(row["trace_id"])
            if (_family(row["family"]) not in families and _stamp(row["available_at"]) < cutoff
                    and (origin is None or row["origin"] == origin)):
                result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    export = modes.add_parser("build")
    export.add_argument("manifest", type=Path)
    export.add_argument("--sha256", required=True)
    export.add_argument("--output", type=Path, required=True)
    query = modes.add_parser("select")
    query.add_argument("library", type=Path)
    query.add_argument("--sha256", required=True)
    query.add_argument("--before", required=True)
    query.add_argument("--exclude", action="append", required=True)
    query.add_argument("--origin", choices=_ORIGINS)
    a = parser.parse_args()
    try:
        if a.action == "build":
            print(json.dumps(build(a.manifest, a.sha256, a.output)))
        else:
            for row in select(a.library, a.sha256, before=a.before, exclude=a.exclude, origin=a.origin):
                print(json.dumps(row, allow_nan=False, sort_keys=True))
    except (OSError, KeyError, TypeError, IndexError, ValueError, ImportError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
