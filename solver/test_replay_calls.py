import json
from pathlib import Path
import tempfile
import unittest

from replay_calls import replay


class ReplayTest(unittest.TestCase):
    def test_malformed_reply_survives_and_other_prompts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            saved = root / "saved"
            current = root / "planner_calls"
            saved.mkdir()
            current.mkdir()
            request = {"model": "fixture", "messages": [{"role": "user", "content": "choose"}]}
            for directory in (saved, current):
                (directory / "0001.request.json").write_text(json.dumps(request))
            (saved / "0001.result.json").write_text(json.dumps({"content": "bad json", "status": "error"}))
            self.assertEqual(replay(saved, root, request)["choices"][0]["message"]["content"], "bad json")
            with self.assertRaisesRegex(ValueError, "Different prompt"):
                replay(saved, root, dict(request, model="other"))
