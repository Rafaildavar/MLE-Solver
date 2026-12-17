"""An uncertainty warning is metadata. The experiment itself must stay unchanged."""
from copy import deepcopy
import unittest

from experiment_brief import auc_interval_caveat


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.pair = {
            "metric": "auc", "status": "measured",
            "method_score": 0.9995, "control_score": 1.0,
            "gain_interval": {"status": "estimated", "low": -0.003, "high": 0.0},
        }

    def test_control_only_and_inputs_unchanged(self):
        original = deepcopy(self.pair)
        warning = auc_interval_caveat(self.pair)
        self.assertEqual(warning["reason"], "auc_at_boundary")
        self.assertEqual(warning["roles"], ["control"])
        self.assertEqual(self.pair, original)

    def test_both_endpoints_and_orientation(self):
        both = dict(self.pair, method_score=0.0)
        self.assertEqual(auc_interval_caveat(both)["roles"], ["method", "control"])
        first = dict(both, control_score=0.78)
        self.assertEqual(auc_interval_caveat(first)["roles"], ["method"])

    def test_near_ceiling_and_other_metrics_do_not_trigger(self):
        self.assertIsNone(auc_interval_caveat(dict(self.pair, control_score=0.999999)))
        self.assertIsNone(auc_interval_caveat(dict(self.pair, metric="rmse")))

    def test_unavailable_or_incomplete_interval(self):
        self.assertIsNone(auc_interval_caveat({}))
        self.assertIsNone(auc_interval_caveat(dict(self.pair, status="unmeasured")))
        self.assertIsNone(auc_interval_caveat(dict(self.pair, gain_interval={"status": "unavailable"})))

