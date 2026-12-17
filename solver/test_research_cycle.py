import importlib.util
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from run import recovery_forecast, research, search_card_pair

# The benchmark runner has a different module with the same filename.
spec = importlib.util.spec_from_file_location("solver_program_search", Path(__file__).with_name("code_research.py"))
programs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(programs)


class ResearchCycleTests(unittest.TestCase):
    def test_existing_control_is_prior_to_method_even_if_declared_in_last_probe(self):
        task = {"max_probes": 1, "metric": "RMSE", "direction": "min",
                "idea_card": {"research_question": "Does the method help?", "method": "M", "ablation": "B"}}
        def observe(work, i, action, record, deadline):
            obs = {"trial": i, "winner": 1, "development": [{"index": 0, "score": 3}, {"index": 1, "score": 2}]}
            record["trials"].append({"action": action, "observation": obs})
            return obs
        for ref, status in ((0, "measured"), (False, "unmeasured"), (1, "unmeasured"), (-1, "unmeasured")):
            planner = Mock(side_effect=[{"parent": 0, "paired_control": {"existing_trial": ref}},
                                        {"conclusion": "c", "limitation": "l"}])
            _, _, handoff = programs.run(None, task, None, {"trials": []}, time.monotonic()+10, observe, planner)
            pair = handoff["card_ablation"]
            self.assertEqual(pair["status"], status)
            if status == "measured":
                self.assertEqual((pair["control_trial"], pair["gain"]), (0, 1))
            else:
                self.assertEqual(pair["reason"], "invalid_control_reference")

    def test_edit_alignment_matches_only_a_unique_statement_with_identical_tokens(self):
        edits = [{"old": "gain=rate * x", "new": "gain = 0"}]
        source = "def solve(train, query):\n    gain = rate * x\n    return gain"
        self.assertEqual(programs.align_control_edit(source, edits)[0]["old"], "gain = rate * x")
        for other in (source.replace("rate * x", "rate + x"), source.replace("return gain", "gain = rate * x"),
                      "def solve(train, query):\n    return 'gain = rate * x'"):
            self.assertEqual(programs.align_control_edit(other, edits), edits)

    def test_partial_report_respects_deferred_feedback(self):
        spec = {"metric": "accuracy", "direction": "max", "baseline_score": .1}
        rec = {"card_progress": {"method_trial": 1, "control_trial": 2},
               "trials": [{"observation": {"trial": i, "committed": True}} for i in (1, 2)]}
        result = programs.interrupted_card_result(spec, rec)
        self.assertEqual(result["status"], "unmeasured")
        self.assertNotIn("gain", result)

    def test_configuration_pair_validates_budget_and_candidate_identity(self):
        pair = {"control": "a", "method": "b"}
        card = {"research_question": "Compare a and b", "method": "b", "candidate_pair": pair}
        task = {"idea_card": card, "max_probes": 2, "candidates": {"a": {}, "b": {}}}
        self.assertEqual(search_card_pair(task), pair)
        for update in ({"max_probes": 1}, {"candidates": {"a": {}}}, {"search_profile": "robust-hypothesis"},
                       {"idea_card": dict(card, candidate_pair={"method": "a", "control": "a"})}):
            with self.assertRaises(ValueError):
                search_card_pair(dict(task, **update))

    def test_calibrated_research_handoff_records_both_original_forecasts(self):
        spec = {"candidates": ["a"], "cheap_levels": [64, 256], "target_level": 1024, "loss": "error",
                "level_unit": "training_examples", "max_probes": 2}
        chat = Mock()
        chat.ask.side_effect = [{"action": "probe", "candidate": "a", "level": l, "hypothesis": "measure"}
                                for l in spec["cheap_levels"]] + [
                                    {"action": "finish", "candidate": "a", "predicted_loss": .09, "conclusion": "forecast"}]
        def observe(work, step, action, record, deadline):
            obs = {"candidate": "a", "level": action["level"], "loss": {64: .2, 256: .1}[action["level"]]}
            record["trials"].append({"observation": obs})
            return obs
        with patch("run.observe", side_effect=observe):
            _, action, details = research(None, spec, chat, {"trials": []}, time.monotonic()+10)
        self.assertAlmostEqual(action["predicted_loss"], .07)
        self.assertEqual(details["forecast_calibration"]["planner"], .09)
        self.assertAlmostEqual(details["forecast_calibration"]["reference"], .05)

    def test_precommitted_control_occupies_one_probe_and_keeps_a_negative_card_result(self):
        card = {"research_question": "Does the component improve accuracy?", "method": "Add the component.",
                "ablation": "Remove only the component."}
        control = {"edits": [{"old": "return 1", "new": "return 2"}],
                   "hypothesis": "Removing the component hurts accuracy", "expected": "worse"}
        first = {"parent": 0, "source": "def solve(train, query):\n    return 1", "kind": "method",
                 "hypothesis": "The component improves accuracy", "expected": "better", "paired_control": control}
        other = dict(first, parent=0, source="def solve(train, query):\n    return 3")
        # A later declaration and a free-text claim cannot replace the original pair.
        planner = Mock(side_effect=[first, other, {"conclusion": "The component wins.", "limitation": "Demo."}])
        scores = [{"index": i, "score": s} for i, s in enumerate((0.2, 0.3, 0.4, 0.5))]
        def observe(work, i, action, record, deadline):
            obs = {"trial": i, "committed": True}
            if i == 3:
                obs.update(development=scores, winner=3)
            record["trials"].append({"action": action, "observation": obs})
            return obs
        task = {"max_probes": 3, "direction": "max", "metric": "accuracy",
                "mode": "precommit", "idea_card": card}
        record = {"trials": []}
        _, finish, handoff = programs.run(None, task, None, record, time.monotonic()+10, observe, planner)
        self.assertEqual(planner.call_count, 3)
        self.assertEqual(record["trials"][1]["action"]["proposal"]["edits"], control["edits"])
        self.assertEqual(finish["selected"], 3)
        pair = handoff["card_ablation"]
        self.assertEqual((pair["method_trial"], pair["control_trial"], pair["outcome"]), (1, 2, "worse"))
        self.assertAlmostEqual(pair["gain"], -.1)
        self.assertNotEqual(finish["conclusion"], "The component wins.")
        self.assertEqual(handoff["idea_card"], card)

    def test_unmeasured_control_is_distinct_from_a_measured_tie(self):
        task = {"metric": "RMSE", "direction": "min"}
        rows = [{"index": 1, "score": .5}, {"index": 2, "error": "edit failed"}]
        missing = programs.card_ablation_result(task, rows, 1, 2, None)
        self.assertEqual((missing["status"], missing["reason"], missing["control_error"]),
                         ("unmeasured", "control_failed", "edit failed"))
        self.assertNotIn("gain", missing)
        rows[1] = {"index": 2, "score": .5}
        tie = programs.card_ablation_result(task, rows, 1, 2, None)
        self.assertEqual((tie["status"], tie["gain"], tie["outcome"]), ("measured", 0., "tie"))

    def test_failed_or_out_of_budget_method_never_schedules_a_control(self):
        self.assertEqual(programs.prepare_card_control({}, 2, 1, {"error":"bad program"}), (None, "method_failed"))
        self.assertEqual(programs.prepare_card_control({}, 4, 0, {"score":0.5}), (None, "probe_budget_exhausted"))
        self.assertEqual(programs.prepare_card_control({"paired_control": []}, 1, 3, {"score":0.5}),
                         (None, "invalid_control_plan"))

    def test_program_keeps_edit_anchors_and_other_imports(self):
        code = ('import numpy as np\nimport math\ndef solve(train, query):\n'
                '    import numpy as np\n    # anchor for the next edit\n    return np.mean(train)')
        changed = programs.use_provided_numpy(code)
        self.assertIn("import math\n", changed)
        self.assertIn("    pass\n    # anchor for the next edit", changed)
        self.assertEqual(changed.count("import numpy as np"), 0)
        rebound = code.replace("return np.mean(train)", "np = query\n    return np")
        self.assertEqual(programs.use_provided_numpy(rebound), rebound)
        literal = 'def solve(train, query):\n    return """\nimport numpy as np\n"""'
        self.assertEqual(programs.use_provided_numpy(literal), literal)

    def test_highest_level_recovery_extrapolates_one_log_interval(self):
        measurements = [{"candidate": "a", "level": 64, "loss": .2}, {"candidate": "a", "level": 256, "loss": .1}]
        for target in (1024, 4096):
            expected = recovery_forecast({"level_unit":"training_examples","target_level":target}, measurements, measurements[-1])
            self.assertEqual(expected, (.05, "power_law_two_point"))
        self.assertEqual(recovery_forecast({"target_level":1024}, measurements, measurements[-1]), (.1, "last_observation"))

    def test_comparison_respects_maximization_ties_and_missing_parents(self):
        proposals = [(0,"better"), (1,"worse"), (18,"better")]
        trials = [{"observation":{"trial":i}, "action":{"proposal":{"parent":p,"expected":e}}}
                  for i,(p,e) in enumerate(proposals,1)]
        rows = [{"index":0,"score":1},{"index":1,"score":2},{"index":2,"score":2},{"index":3,"score":5}]
        result = programs.compare_experiments(trials,rows,"max")
        self.assertTrue(result[0]["supported"])
        self.assertEqual(result[1]["outcome"], "tie")
        self.assertFalse(result[1]["supported"])
        self.assertNotIn("supported", result[2])

    def test_proposal_failure_before_measurement_is_propagated(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            programs.run(Path(tmp), {"max_probes":1}, None, {"trials":[]}, time.monotonic()+3,
                         Mock(), Mock(side_effect=RuntimeError("planner failed")))
