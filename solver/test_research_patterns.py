import unittest

import numpy as np
import pandas as pd

from run import curve_forecast, refinement_evidence
from tabular import Table


class ResearchPatternTests(unittest.TestCase):
    def test_refinement_only_attributes_one_effective_change(self):
        parent = {"id": 1, "recipe": {"family": "rbf"}, "score": 3.0}
        trial = {"recipe": {"family": "rbf", "strength": 0.5}, "score": 2.0}
        self.assertEqual(refinement_evidence(parent, trial, False),
                         {"parent_id": 1, "parameter": "strength", "before": 1, "after": 0.5, "dev_gain": 1})
        for recipe in ({"family": "rbf", "strength": 1}, {"family": "linear"},
                       {"family": "rbf", "strength": 0.5, "top_k": 3}):
            self.assertIsNone(refinement_evidence(parent, dict(trial, recipe=recipe), False))

    def test_curve_uses_same_candidate_and_caps_extrapolation(self):
        spec = {"level_unit": "training_examples", "target_level": 1024}
        obs = [{"candidate": "a", "level": 64, "loss": .20},
               {"candidate": "b", "level": 128, "loss": .80},
               {"candidate": "a", "level": 256, "loss": .10}]
        pred, method = curve_forecast(spec, obs, obs[-1])
        self.assertEqual(method, "inverse_sqrt_two_point")
        self.assertAlmostEqual(pred, .05)
        self.assertEqual(curve_forecast(dict(spec,target_level=4096), obs, obs[-1]), (pred, method))
        for inputs in [({"target_level": 1024}, obs), (spec, obs[1:]), (spec, [dict(obs[0],loss=.08),obs[-1]])]:
            self.assertEqual(curve_forecast(*inputs, obs[-1]), (.10, "last_observation"))

    def test_blend_requires_both_halves_and_refit_budget(self):
        table = Table.__new__(Table)
        table.binary, table.target, table.seed = False, "y", 7
        table.dev = pd.DataFrame({"y": np.zeros(16)})
        trial = [{"id": 1, "recipe": {"family":"linear"}, "score":1, "fit_s":2},
                 {"id": 2, "recipe": {"family":"trees"}, "score":1.5, "fit_s":2}]
        preds = {1:np.ones(16), 2:np.full(16,-1.5)}
        chosen, score, audit = table.select_submission(trial,preds,60)
        self.assertEqual(chosen, {"family":"blend", "members":[t["recipe"] for t in trial]})
        self.assertEqual(score,.25)
        self.assertEqual(audit["partner_id"],2)
        self.assertEqual(table.select_submission(trial,preds,4)[0],trial[0]["recipe"])
        from sklearn.model_selection import train_test_split
        left, right = train_test_split(np.arange(16),test_size=.5,random_state=7)
        preds[2][left], preds[2][right] = -1, 1.5
        trial[1]["score"] = table.score(table.dev.y,preds[2])
        chosen, _, audit = table.select_submission(trial,preds,60)
        self.assertEqual(chosen,trial[0]["recipe"])
        self.assertEqual(audit["comparisons"][0]["decision"],"insufficient_gain")

    def test_reproduce_rejects_nested_blends(self):
        table = Table.__new__(Table)
        table.cols = ["x"]
        blend = {"family":"blend", "members":[{"family":"linear"}, {"family":"trees"}]}
        self.assertEqual(table.validate(blend),blend)
        with self.assertRaises(ValueError):
            table.validate({"family":"blend","members":[blend,{"family":"linear"}]})
        with self.assertRaises(ValueError):
            table.validate_candidate(blend)
