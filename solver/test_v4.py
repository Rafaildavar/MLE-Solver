"""Card execution, bounded recovery and evidence regressions for solver v4."""
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evidence
from run import (curve_plan, recipe_pair, research, rescue_probes, scheduled_candidates,
                 search_card_pair, tabular)
from tabular import Table

# The benchmark package also has a module named code_research.
module = importlib.util.spec_from_file_location("solver_programs", Path(__file__).with_name("code_research.py"))
code = importlib.util.module_from_spec(module)
module.loader.exec_module(code)


def make_table(directory, missing=False, categorical=False):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({"id": range(100), "x": rng.normal(size=100), "z": rng.normal(size=100)})
    frame["y"] = frame.x ** 2 + frame.z
    if missing:
        frame.loc[::4, "z"] = np.nan
    if categorical:
        frame["cat"] = (["red", "blue", "missing", None] * 20) + ["unseen"] * 20
    for part, df in (("fit", frame[:60]), ("dev", frame[60:80]), ("test", frame[80:].drop(columns="y"))):
        df.to_csv(directory / f"{part}.csv", index=False)
    return Table(directory, dict(target="y", seed=41, id="id", metric="rmse"))


class TableChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_sparse_has_no_free_parameters_and_scales_target(self):
        t = make_table(self.work)
        recipe = t.validate({"family": "sparse_poly"})
        pred = t.predict(recipe, t.fit, t.dev[t.cols])
        other = t.fit.copy()
        other["y"] = 7 * other["y"] - 4
        np.testing.assert_allclose(t.predict(recipe, other, t.dev[t.cols]), pred * 7 - 4)
        for option in (dict(degree=4), dict(top_k=2), dict(strength=1)):
            with self.assertRaises(ValueError):
                t.validate(dict(recipe, **option))
        t.binary = True
        with self.assertRaises(ValueError):
            t.validate(recipe)

    def test_missing_indicator_requires_fit_evidence(self):
        t = make_table(self.work)
        t.dev.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            t.validate({"family": "linear_missing"})
        t = make_table(self.work, missing=True)
        recipe = t.validate({"family": "linear_missing"})
        fit = t.pipeline(recipe, t.fit).fit(t.fit[t.cols], t.fit.y)
        self.assertEqual(fit[-1].n_features_in_, 3)
        self.assertTrue(np.isfinite(t.evaluate(recipe)))

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "optional dependency")
    def test_native_categories_unseen_and_missing_roundtrip(self):
        t = make_table(self.work, missing=True, categorical=True)
        recipe = t.validate({"family": "catboost"})
        t.submit(recipe)
        content = (self.work / "submission.csv").read_bytes()
        t.submit(recipe)
        self.assertEqual(content, (self.work / "submission.csv").read_bytes())
        self.assertTrue(np.isfinite(pd.read_csv(self.work / "submission.csv").y).all())

    def test_missing_dependency_preserves_non_catboost_recipe(self):
        t = make_table(self.work, categorical=True)
        chat, record = Mock(), {"trials": []}
        chat.ask.side_effect = [{"candidates": [{"family": "linear"}]}, {"finish": True}]
        with patch("importlib.util.find_spec", return_value=None):
            tabular(self.work, t.spec, chat, record, time.monotonic() + 60)
        self.assertEqual(record["skipped_local"][0]["reason"], "missing_optional_dependency")
        self.assertTrue((self.work / "submission.csv").is_file())

    def test_no_optional_candidate_near_deadline(self):
        t = make_table(self.work, categorical=True)
        chat, record = Mock(), {"trials": []}
        chat.ask.side_effect = [{"candidates": [{"family": "linear"}]}, {"finish": True}]
        with patch("importlib.util.find_spec", return_value=object()):
            tabular(self.work, t.spec, chat, record, time.monotonic() + 8)
        self.assertIn({"recipe": {"family": "catboost"}, "reason": "refit_budget"}, record["skipped_local"])

    def test_fixed_blend_cannot_compare_to_itself_by_reversing_order(self):
        t = make_table(self.work)
        a, b = {"family": "linear"}, {"family": "trees"}
        method = {"family": "blend", "members": [a, b], "weight": .7}
        equivalent = dict(method, members=[b, dict(a, strength=1)], weight=.3)
        card = {"research_question": "Which recipe?", "method": "M",
                "recipe_pair": dict(method=method, control=equivalent)}
        with self.assertRaises(ValueError):
            recipe_pair(card, t)
        card["recipe_pair"]["control"] = dict(method, members=[a, a])
        with self.assertRaises(ValueError):
            recipe_pair(card, t)

    def test_declared_blend_never_becomes_a_nested_submission(self):
        t = make_table(self.work)
        a, b = {"family": "linear"}, {"family": "trees"}
        blend = {"family": "blend", "members": [a, b], "weight": .7}
        trials = [dict(id=1, score=1., recipe=blend, fit_s=.1), dict(id=2, score=2., recipe=a, fit_s=.1)]
        selected, score, _ = t.select_submission(trials, {1: np.zeros(20), 2: np.ones(20)}, 100)
        self.assertEqual(t.validate(selected), blend)
        self.assertEqual(score, 1.)

    def test_interval_respects_identical_predictions_and_budget(self):
        t = make_table(self.work)
        a = np.arange(len(t.dev), dtype=float)
        self.assertEqual(t.paired_interval(a, a, 1)["status"], "unavailable")
        result = t.paired_interval(a, a, 30)
        self.assertEqual((result["low"], result["high"]), (0., 0.))

    def test_stratified_interval_handles_ties_and_nonstandard_class_labels(self):
        t = make_table(self.work)
        t.binary = True
        y = np.array([3, 5] * 10)
        t.dev["y"] = y
        control, method = np.ones(20), y.astype(float)
        result = t.paired_interval(method, control, 60)
        gain = roc_auc_score(y, method) - roc_auc_score(y, control)
        self.assertEqual((result["low"], result["high"]), (gain, gain))
        t.dev["y"] = [3] * 18 + [5] * 2
        self.assertEqual(t.paired_interval(method, control, 60)["reason"], "small_class")

    def test_non_iid_dev_does_not_get_an_iid_interval(self):
        t = make_table(self.work)
        spec = dict(t.spec, dev_sampling="grouped", idea_card=dict(research_question="Q", method="M",
                    recipe_pair=dict(method={"family": "trees"}, control={"family": "linear"})))
        chat = Mock()
        chat.ask.return_value = {"finish": True}
        _, _, details = tabular(self.work, spec, chat, {"trials": []}, time.monotonic() + 60)
        self.assertEqual(details["card_comparison"]["gain_interval"]["reason"], "non_iid_dev")
        self.assertFalse((self.work / "card_predictions.json").exists())


class InteractiveChecks(unittest.TestCase):
    def setUp(self):
        self.spec = dict(candidates=["a", "b", "c", "d"], cheap_levels=[4, 8], target_level=16,
                         loss="error", max_probes=6, level_unit="training_examples")

    def test_curve_plan_rejects_bad_levels_identity_and_budget(self):
        valid = dict(control="a", method="b", levels=[4, 8])
        card = dict(research_question="Which?", method="b", curve_pair=valid)
        self.assertEqual(curve_plan(dict(self.spec, idea_card=card)), valid)
        for change in (dict(levels=[4, 16]), dict(levels=[4, 4]), dict(levels=[8, 4]), dict(levels=[]),
                       dict(method="a"), dict(control="unknown")):
            with self.assertRaises(ValueError):
                curve_plan(dict(self.spec, idea_card=dict(card, curve_pair=dict(valid, **change))))
        with self.assertRaises(ValueError):
            curve_plan(dict(self.spec, idea_card=card, max_probes=3))

    def test_two_rung_recovery_is_bounded_and_promotes_only_survivors(self):
        chat, record = Mock(), {"trials": []}
        chat.ask.side_effect = RuntimeError("offline")

        def observe(work, step, action, rec, limit):
            self.assertEqual(step, len(rec["trials"]) + 1)
            value = dict(candidate=action["candidate"], level=action["level"],
                         loss=(4 - "abcd".index(action["candidate"])) / action["level"])
            rec["trials"].append(dict(action=action, observation=value))
            return value

        with patch("run.observe", side_effect=observe):
            step, final, details = research(None, self.spec, chat, record, time.monotonic() + 20)
        self.assertEqual((step, final["candidate"], details["probes"]), (7, "d", 6))
        self.assertEqual([x["action"]["candidate"] for x in record["trials"][4:]], ["d", "c"])
        self.assertFalse(any(t["action"]["level"] == 16 for t in record["trials"]))

    def test_no_new_recovery_probe_when_time_is_short_or_upper_level_seen(self):
        with patch("run.observe") as obs:
            rescue_probes(None, self.spec, {"trials": []}, time.monotonic()+2, set())
            rescue_probes(None, self.spec, {"trials": []}, time.monotonic()+60, {("a", 8)})
            obs.assert_not_called()

    def test_robust_pair_requires_a_third_probe_and_a_prospective_control(self):
        spec = dict(self.spec, default="a", search_profile="robust-hypothesis")
        pair = dict(method="b", control="c", expected="better", reason="lower noise")
        spec["idea_card"] = dict(research_question="Q", method="b", candidate_pair=pair)
        with self.assertRaises(ValueError):
            search_card_pair(spec)
        pair.update(control_expected="better", control_reason="reduce bias")
        with self.assertRaises(ValueError):
            search_card_pair(dict(spec, max_probes=2))
        schedule = scheduled_candidates(spec, search_card_pair(spec))
        self.assertEqual([a["candidate"] for a in schedule], ["a", "c", "b"])
        pair.update(method="a")
        self.assertEqual(scheduled_candidates(spec, search_card_pair(spec))[1]["expected"], "worse")


class ProgramChecks(unittest.TestCase):
    def setUp(self):
        self.interface = {"numpy": ["asarray", "full", "mean"], "methods": ["shape"], "builtins": ["float"]}

    def test_numeric_normalization_is_local_and_preserves_comments(self):
        src = ("def solve(train, query):\n"
               "    x = np.asarray(train, dtype=float)\n"
               "    y = np.full_like(x, 2.5)  # np.full_like\n"
               "    y[0] = np.nan\n"
               "    return np.isnan(y)\n")
        fixed = code.numeric_compatibility(src, self.interface)
        self.assertIn("# np.full_like", fixed)
        self.assertIn("np.full(a.shape", fixed)
        # Compare these two fixed, locally defined test programs.
        for text in (src, fixed):
            context = {"np": np}
            exec(text, context)
            np.testing.assert_array_equal(context["solve"]([1., 2.], {}), [True, False])

    def test_no_rewriting_shadowed_bindings_or_unknown_dtypes(self):
        for text in ("def solve(train, np): return np.isnan(train)",
                     "def solve(train, query): return np.full_like(train, 3.5)",
                     "def solve(train, query): return 'np.nan'",
                     "def solve(train, query): return np.isnan(train, out=query)"):
            self.assertEqual(code.numeric_compatibility(text, self.interface), text)

    def test_program_ancestry_resolves_only_unique_ordered_replacements(self):
        sources = {1: "abc"}
        plan = dict(parent=1, edits=[{"old": "ab", "new": "xy"}, {"old": "yc", "new": "z"}])
        self.assertEqual(code.materialize_program(plan, sources), "xz")
        for bad in (dict(plan, parent=True), dict(plan, source="xyz"), dict(plan, edits=[]),
                    dict(plan, edits=[{"old": "missing", "new": "m"}])):
            self.assertIsNone(code.materialize_program(bad, sources))
        self.assertIsNone(code.materialize_program(plan, {1: "abcabc"}))

    def test_identical_ast_is_distinct_from_a_metric_tie(self):
        self.assertTrue(code.same_program("x=1", "x = 1  # change"))
        self.assertFalse(code.same_program("x=1", "x=2"))
        self.assertFalse(code.same_program("broken : (", "broken : ("))

    def test_source_can_reuse_a_baseline_in_the_last_slot(self):
        base, method = "def solve(a, b): return 1", "def solve(a, b): return 2"
        spec = dict(idea_card=dict(method="M", research_question="Q", ablation="baseline"),
                    max_probes=1, metric="RMSE", direction="min", baseline_source=base)
        plan = dict(hypothesis="baseline loses", expected="worse", source=base)
        planner = Mock(side_effect=[dict(parent=0, source=method, paired_control=plan),
                                    dict(conclusion="Made-up 12345", limitation="Made-up 12345")])
        def observe(work, step, action, rec, deadline):
            result = dict(trial=1, winner=1, development=[dict(index=0, score=2), dict(index=1, score=1)])
            rec["trials"].append(dict(action=action, observation=result))
            return result
        record = {"trials": []}
        _, finish, hand = code.run(None, spec, None, record, time.monotonic()+10, observe, planner)
        self.assertEqual(hand["card_ablation"]["gain"], 1.)
        self.assertEqual(hand["card_ablation"]["control_trial"], 0)
        self.assertNotIn("12345", str(finish))
        self.assertEqual(record["planner_summary"]["status"], "unverified")

    def test_mismatch_and_unmeasured_gain_fail_verification(self):
        pair = dict(status="measured", method_score=.3, control_score=.6, gain=.3, outcome="better")
        evidence.check_gain(pair, "min", .3, .6)
        for invalid in (dict(pair, gain=-.3), dict(pair, status="unmeasured"), dict(pair, method_score=1.)):
            with self.assertRaises(ValueError):
                evidence.check_gain(invalid, "min", .3, .6)

