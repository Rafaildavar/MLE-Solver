"""Chat adapter that replays saved visible model replies after an exact request match."""
import argparse
import json
from pathlib import Path
import sys


def replay(archive, work, payload):
    calls = work / "planner_calls"
    # The provider atomically persists the current request before it invokes this adapter.
    pending = [p for p in calls.glob("*.request.json")
               if not p.with_name(p.name.replace(".request.", ".result.")).exists()]
    if len(pending) != 1:
        raise ValueError("Expected one pending request in the fresh workspace")
    name = pending[0].name
    if json.loads((archive / name).read_text()) != payload:
        raise ValueError(f"Different prompt or model settings at {name}")
    receipt = json.loads((archive / name.replace(".request.", ".result.")).read_text())
    content = receipt["content"]
    if not isinstance(content, str):
        raise ValueError(f"No recorded model reply for {name}")
    metadata = receipt.get("metadata") or {}
    return {"model": metadata.get("model", payload["model"]),
            "choices": [{"message": {"content": content}, "finish_reason": metadata.get("finish_reason")}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original workspace/planner_calls directory")
    args = parser.parse_args()
    response = replay(args.archive, Path.cwd(), json.load(sys.stdin))
    print(json.dumps(response, ensure_ascii=False))
