import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import pandas as pd

from provider import Chat
from run import refit_validated, research, tabular
from tabular import Table


class SolverTests(unittest.TestCase):
    def test_refit_tries_validated_fallbacks_in_development_order(self):
        table = Mock(binary=False)
        table.submit.side_effect = [ValueError("refit capacity"), TypeError("refit failure"), None]
        first = {"family": "polynomial"}
        second = {"family": "trees"}
        last = {"family": "linear"}
        trials = [{"recipe": last, "score": 3.0}, {"recipe": first, "score": 1.0},
                  {"recipe": second, "score": 2.0}]
        record = {"ensemble_selection": {}}
        actual = refit_validated(table, first, 1.0, trials, record, time.monotonic() + 10)
        self.assertEqual(actual, (last, 3.0))
        self.assertEqual(table.submit.call_args_list, [call(first), call(second), call(last)])
        self.assertEqual(record["recovery"]["strategy"], "next_validated_recipe_after_refit")
        self.assertEqual([entry["recipe"] for entry in record["ensemble_selection"]["refit_failures"]],
                         [first, second])

    def test_https_retries_once_within_budget_and_keeps_reasoning_out_of_trace(self):
        from io import BytesIO
        from urllib.error import HTTPError
        from unittest.mock import Mock

        response = {
            "model": "reasoner",
            "choices": [
                {
                    "message": {
                        "content": '{"finish":true}',
                        "reasoning_content": "private provider field",
                    }
                }
            ],
        }
        opener = Mock()
        opener.open.side_effect = [
            HTTPError("https://example.org/v1", 429, "rate limit", {"Retry-After": "2"}, None),
            BytesIO(json.dumps(response).encode()),
        ]
        with patch("provider.build_opener", return_value=opener), patch("provider.time.sleep") as sleep:
            client = Chat("reasoner", "https://example.org/v1", "test-only", effort="medium")
            self.assertEqual(
                client.ask([{"role": "user", "content": "test"}], time.monotonic() + 30),
                {"finish": True},
            )
        sleep.assert_called_once_with(3)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.org/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only")
        self.assertEqual(json.loads(request.data)["reasoning_effort"], "medium")
        self.assertNotIn("private provider field", json.dumps(client.calls))

    def test_planner_scores_and_refits_only_valid_recipes(self):
        class Planner:
            def __init__(self):
                self.turn = 0

            def ask(self, messages, deadline):
                self.turn += 1
                if self.turn == 1:
                    return {"candidates": [{"family": "unknown"}, {"family": "linear"}]}
                self.feedback = json.loads(messages[-1]["content"])["development"]
                return {"finish": True}

        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            spec = dict(id="id", target="y", seed=41, metric="rmse")
            data = pd.DataFrame({"id": range(20), "x": range(20), "y": range(20)})
            for name, part in (
                ("fit", data[:12]),
                ("dev", data[12:16]),
                ("test", data[16:].drop(columns="y")),
            ):
                part.to_csv(w / f"{name}.csv", index=False)
            planner, record = Planner(), {"trials": []}
            _, decision, handoff = tabular(w, spec, planner, record, time.monotonic() + 60)
            self.assertNotIn("recovery", record)
            self.assertEqual(decision["selected"], {"family": "linear"})
            self.assertIn("error", planner.feedback[0])
            self.assertIn("score", planner.feedback[1])
            original = (w / "submission.csv").read_bytes()
            table = Table(w, spec)
            table.submit(table.validate(json.loads((w / "recipe.json").read_text())))
            self.assertEqual(original, (w / "submission.csv").read_bytes())
            self.assertEqual(list(pd.read_csv(w / "submission.csv").id), list(range(16, 20)))

    def test_reasoning_provider_returns_only_final_json_to_planner(self):
        wire = {
            "model": "some-other-model",
            "choices": [
                {
                    "message": {
                        "reasoning_content": "private reasoning text",
                        "content": '```json\n{"finish": true}\n```',
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 42},
        }
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder) / "adapter.py"
            adapter.write_text(
                "import json,sys\nassert json.load(sys.stdin)['model']=='some-other-model'\n"
                f"print({json.dumps(json.dumps(wire))})\n"
            )
            import shlex

            chat = Chat(
                "some-other-model",
                "http://localhost:8080/v1",
                None,
                shlex.join([sys.executable, str(adapter)]),
            )
            self.assertEqual(
                chat.ask([{"role": "user", "content": "test"}], time.monotonic() + 20), {"finish": True}
            )
            self.assertTrue(chat.calls[0]["reasoning_observed"])
            self.assertNotIn("private reasoning text", json.dumps(chat.calls))

    def test_research_recovers_using_only_highest_observed_level(self):
        from unittest.mock import Mock

        spec = dict(candidates=["a", "b"], cheap_levels=[20, 50], target_level=100, loss="RMSE", max_probes=2)
        actions = [
            {"action": "probe", "candidate": "a", "level": 20, "hypothesis": "screen"},
            {"action": "probe", "candidate": "b", "level": 50, "hypothesis": "confirm"},
        ]
        chat = Mock()
        chat.ask.side_effect = actions + [actions[-1], actions[-1]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (a, loss) in enumerate(zip(actions, [0.0, 0.12]), 1):
                (root / f"observation-{i}.json").write_text(json.dumps(dict(candidate=a["candidate"], level=a["level"], loss=loss)))
            record = {"trials": []}
            step, answer, details = research(root, spec, chat, record, time.monotonic() + 30)
            self.assertEqual((step, answer["candidate"], answer["predicted_loss"], details["probes"]), (3, "b", 0.12, 2))
            self.assertEqual(record["recovery"]["cause"], "invalid_research_action")

    def test_provider_failure_without_observations_is_a_failed_attempt(self):
        from unittest.mock import Mock

        chat = Mock()
        chat.ask.side_effect = RuntimeError("provider unavailable")
        spec = dict(candidates=["a"], cheap_levels=[1], target_level=4, loss="RMSE", max_probes=1)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            research(Path(tmp), spec, chat, {"trials": []}, time.monotonic()+10)

    def test_second_round_outage_preserves_validated_recipe_and_predictions(self):
        from unittest.mock import Mock

        chat = Mock()
        chat.ask.side_effect = [{"candidates": [{"family": "linear"}]}, RuntimeError("transport failed")]
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            data = pd.DataFrame({"id": range(20), "x": range(20), "y": range(20)})
            for name, part in [("fit", data[:12]), ("dev", data[12:16]), ("test", data[16:].drop(columns="y"))]:
                part.to_csv(w / f"{name}.csv", index=False)
            record = {"trials": []}
            _, answer, handoff = tabular(w, dict(id="id", target="y", seed=1, metric="rmse"), chat, record, time.monotonic()+30)
            self.assertEqual(record["recovery"]["strategy"], "best_validated_recipe")
            self.assertEqual(answer["selected"], {"family": "linear"})
            self.assertEqual(handoff["submission"], "submission.csv")
            self.assertEqual(pd.read_csv(w / "submission.csv").id.tolist(), [16, 17, 18, 19])

    def test_tabular_cold_start_uses_a_scored_local_recipe(self):
        from unittest.mock import Mock

        rejected = {"candidates": [{"family": "unknown"}]}
        cases = [
            ([RuntimeError("adapter unavailable")], "RuntimeError", 0),
            ([rejected, rejected], "no_valid_recipe", 2),
        ]
        spec = dict(id="id", target="y", seed=41, metric="rmse")
        for replies, cause, rejected_count in cases:
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                data = pd.DataFrame({"id": range(20), "x": range(20), "y": range(20)})
                for name, part in [("fit", data[:12]), ("dev", data[12:16]), ("test", data[16:].drop(columns="y"))]:
                    part.to_csv(work / f"{name}.csv", index=False)
                planner, record = Mock(), {"trials": []}
                planner.ask.side_effect = replies
                deadline = time.monotonic() + 30
                _, answer, _ = tabular(work, spec, planner, record, deadline)
                self.assertLess(planner.ask.call_args.args[1], deadline)
                self.assertEqual(planner.ask.call_count, len(replies))
                self.assertEqual(record["recovery"], {"strategy": "local_linear_baseline", "cause": cause})
                self.assertEqual(sum("error" in t for t in record["trials"]), rejected_count)
                trial = record["trials"][-1]
                self.assertEqual(trial["source"], "local_fallback")
                self.assertEqual(answer["development_score"], Table(work, spec).evaluate({"family": "linear"}))
                self.assertEqual(trial["score"], answer["development_score"])

    def test_research_accepts_zero_forecast(self):
        from unittest.mock import Mock

        spec = dict(
            candidates=["a"], cheap_levels=[20, 50], target_level=100, loss="RMSE", max_probes=1
        )
        chat = Mock()
        chat.ask.return_value = {
            "action": "finish",
            "candidate": "a",
            "predicted_loss": 0,
            "conclusion": "zero on dev",
        }
        with tempfile.TemporaryDirectory() as folder:
            step, _, details = research(Path(folder), spec, chat, {"trials": []}, time.monotonic() + 20)
            self.assertEqual((step, details["predicted_loss"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
