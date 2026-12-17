"""One offline Chat Completions response from a public, prebuilt action fixture."""
import json
import os
from pathlib import Path
import sys


def main():
    request = json.load(sys.stdin)
    fixture = json.loads(Path(os.environ["MLE_REPLAY_FIXTURE"]).read_text())
    if request["model"] != fixture["model"]:
        raise ValueError("Replay model mismatch")
    cursor = Path("replay_cursor.json")
    idx = json.loads(cursor.read_text()) if cursor.exists() else 0
    events = fixture["events"]
    if idx >= len(events):
        raise ValueError("Unexpected extra model call")
    event = events[idx]
    cursor.write_text(json.dumps(idx + 1))
    if event.get("fault") == "adapter":
        return 1
    text = "{" if event.get("fault") == "json" else json.dumps(event["answer"])
    print(json.dumps({"model": request["model"], "choices": [{"finish_reason": "stop",
                      "message": {"role": "assistant", "content": text}}]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
