"""Restrictions for the additional high-cardinality linear reference."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tabular import Table
from run import tabular


class WideTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        frame = pd.DataFrame({"id": range(240), "site": ["s" + str(i % 30) for i in range(240)],
                              "x": np.arange(240) % 7, "y": np.arange(240) % 3 == 0})
        frame.loc[180:, "site"] = "new"
        frame.loc[::37, "site"] = None
        for part, df in (("fit", frame[:180]), ("dev", frame[180:210]), ("test", frame[210:].drop(columns="y"))):
            df.to_csv(self.work / (part + ".csv"), index=False)
        self.t = Table(self.work, dict(target="y", seed=41, id="id", metric="auc"))
        self.r = {"family": "linear_wide"}

    def test_expansion_does_not_modify_old_recipe(self):
        t = self.t
        self.assertEqual(self.r, t.validate(self.r))
        for recipe, width in ((self.r, 31), ({"family": "linear"}, 25)):
            model = t.pipeline(recipe, t.fit).fit(t.fit[t.cols], t.fit.y)
            self.assertEqual(model[-1].n_features_in_, width)
            self.assertTrue(np.isfinite(t.evaluate(recipe)))
        t.submit(self.r)
        first = (t.work / "submission.csv").read_bytes()
        t.submit(self.r)
        self.assertEqual(first, (t.work / "submission.csv").read_bytes())

    def test_requirements_checked_on_fit(self):
        t = self.t
        with self.assertRaises(ValueError):
            t.validate(dict(self.r, strength=1))
        t.binary = False
        self.assertFalse(t.can_widen_categories())
        t.binary = True
        t.fit["site"] = ["x" + str(i) for i in range(len(t.fit))]
        self.assertFalse(t.can_widen_categories())
        t.fit["site"] = ["x" + str(i % 24) for i in range(len(t.fit))]
        with self.assertRaises(ValueError):
            t.validate(self.r)

    def test_temporal_respects_explicit_candidate_and_skips_automatic_additions(self):
        for requested in (False, True):
            with self.subTest(requested=requested):
                chat, record = Mock(), {"trials": []}
                chat.ask.side_effect = [{"candidates": [self.r if requested else {"family": "linear"}]},
                                        {"finish": True}]
                spec = dict(self.t.spec, dev_sampling="temporal")
                tabular(self.work, spec, chat, record, time.monotonic() + 60)
                wide = [t for t in record["trials"] if t["recipe"] == self.r and "score" in t]
                self.assertEqual(len(wide), int(requested))
                skipped = {t["recipe"]["family"] for t in record["skipped_local"]
                           if t["reason"] == "temporal_requires_explicit_recipe"}
                self.assertEqual(skipped, {"catboost"} if requested else {"catboost", "linear_wide"})

    def test_strict_optional_import_warning_is_a_failed_trial(self):
        import builtins

        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == "catboost":
                raise RuntimeWarning("incompatible binary")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded):
            with self.assertRaisesRegex(ValueError, "Optional CatBoost import failed"):
                self.t.evaluate({"family": "catboost"})

    def test_budget_is_bound_for_test_and_refit(self):
        t = self.t
        t.cat = ["site"] * 32
        self.assertFalse(t.can_widen_categories())
        t.cat = ["site"]
        test = t.test
        t.test = range(40_000)
        self.assertFalse(t.can_widen_categories())
        t.test = test
        t.dev = range(38_700)
        self.assertFalse(t.can_widen_categories())
        with self.assertRaises(ValueError):
            t.validate(self.r)

