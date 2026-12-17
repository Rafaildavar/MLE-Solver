"""New numerical recipes, splitting, uncertainty and prediction reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import recipes
from sampling import auc_sensitivity, dependent_interval
from tabular import Table
from validation import DevelopmentFits, save_predictions, selection_prediction


def table_at(work, *, binary=False, categorical=False, clock=False, group=False, mutate=None, **options):
    n = 720
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    frame = pd.DataFrame(dict(id=np.arange(n), x=x, z=rng.normal(size=n), y=np.exp(.1*x + 1)))
    if binary:
        frame["y"] = (x > 0).astype(int)
    if categorical:
        frame["label"] = ["v"+str(i % 40) for i in range(n)]
        frame.loc[10, "label"] = None
        frame.loc[552, "label"] = "previously-unseen"
    if group:
        frame["patient"] = frame.id // 8
        options.update(dev_sampling="grouped", group_column="patient")
    if clock:
        frame["date"] = pd.date_range("2020-01-01", periods=n, freq="h").strftime("%Y-%m-%dT%H:%M:%SZ")
        options.update(dev_sampling="temporal", time_column="date")
    parts = [frame.iloc[:480].copy(), frame.iloc[480:600].copy(), frame.iloc[600:].drop(columns="y").copy()]
    if mutate:
        mutate(*parts)
    for name, part in zip(("fit", "dev", "test"), parts):
        part.to_csv(work / (name+".csv"), index=False)
    return Table(work, dict(target="y", seed=77, id="id", metric="auc" if binary else "rmse", **options))


class TableTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_numeric_extensions_refit(self):
        table = table_at(self.work)
        for family in ("additive_spline", "log_mean", "sparse_linear", "huber"):
            with self.subTest(family=family):
                recipe = table.validate(dict(family=family))
                self.assertTrue(np.isfinite(table.evaluate(recipe)))
                table.submit(recipe)
                forecast = pd.read_csv(self.work / "submission.csv")
                self.assertEqual(len(forecast), 120)
                self.assertTrue(np.isfinite(forecast.y).all())
                with self.assertRaises(ValueError):
                    table.validate(dict(recipe, depth=2))

    def test_numeric_probabilities(self):
        table = table_at(self.work, binary=True)
        for family in ("gaussian_nb", "sparse_pairs"):
            r = table.validate(dict(family=family))
            p = table.predict(r, table.fit, table.dev[table.cols])
            self.assertTrue(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())
            self.assertGreater(table.score(table.dev.y, p), .95)
        with self.assertRaises(ValueError):
            table.validate(dict(family="huber"))

    def test_positive_only(self):
        table = table_at(self.work)
        recipe = dict(family="log_mean")
        table.dev.loc[table.dev.index[0], "y"] = 0
        self.assertTrue(np.isfinite(table.evaluate(table.validate(recipe))))
        with self.assertRaisesRegex(ValueError, "positive"):
            table.submit(recipe)
        table.fit.loc[table.fit.index[0], "y"] = 0
        with self.assertRaises(ValueError):
            table.validate(recipe)

    def test_log_correction_is_arithmetic_mean_for_constant_covariates(self):
        table = table_at(self.work)
        table.fit[["x", "z"]] = 0.
        p = table.predict(dict(family="log_mean"), table.fit, table.dev[table.cols])
        np.testing.assert_allclose(p, table.fit.y.mean())

    def test_impact_never_uses_development_labels(self):
        table = table_at(self.work, categorical=True)
        recipe = table.validate(dict(family="impact"))
        x = table.dev[table.cols]
        first = table.predict(recipe, table.fit, x)
        self.assertTrue(np.isfinite(first).all())
        table.dev["y"] = -10000.
        np.testing.assert_array_equal(first, table.predict(recipe, table.fit, x))
        table.spec["dev_sampling"] = "grouped"
        self.assertFalse(recipes.available(table, "impact"))

    def test_target_encoder_uses_out_of_fold_fit(self):
        table = table_at(self.work, categorical=True)
        fitted = []
        encoder = recipes.TargetEncoder
        class Track(encoder):
            def fit_transform(self, x, y):
                fitted.append((len(y), self.cv, self.shuffle, self.random_state))
                return super().fit_transform(x, y)
        with patch.object(recipes, "TargetEncoder", Track):
            table.evaluate(dict(family="impact"))
        self.assertEqual(fitted, [(480, 5, True, 77)])

    def test_sparse_category_ridge_matches_direct_fit(self):
        table = table_at(self.work, categorical=True)
        recipe = table.validate(dict(family="category_ridge"))
        y = table.fit.y
        scale = StandardScaler().fit(table.fit[table.numeric])
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(table.fit[table.cat])
        def direct(frame):
            return np.column_stack((scale.transform(frame[table.numeric]), encoder.transform(frame[table.cat])))
        expected = Ridge().fit(direct(table.fit), y).predict(direct(table.dev))
        p = table.predict(recipe, table.fit, table.dev[table.cols])
        np.testing.assert_allclose(p, expected, rtol=1e-6, atol=1e-7)
        table.dev["y"] = -100.
        np.testing.assert_array_equal(p, table.predict(recipe, table.fit, table.dev[table.cols]))

    def test_high_cardinality_budget_and_non_iid_guards(self):
        table = table_at(self.work, categorical=True, group=True)
        self.assertIn("category_ridge", dict(recipes.candidates(table)))
        self.assertNotIn("impact", dict(recipes.candidates(table)))
        table.spec["dev_sampling"] = "temporal"
        self.assertFalse(recipes.available(table, "category_ridge"))
        table.spec["dev_sampling"] = "iid"
        table.test = range(600_000)
        self.assertFalse(recipes.available(table, "category_ridge"))
        self.assertFalse(recipes.available(table_at(self.work, binary=True, categorical=True), "category_ridge"))

    def test_sparse_ridge_without_numeric_features(self):
        def mutate(*parts):
            for frame in parts:
                frame.drop(columns=["x","z"],inplace=True)
        table = table_at(self.work, categorical=True, mutate=mutate)
        self.assertTrue(np.isfinite(table.evaluate(dict(family="category_ridge"))))

    def test_time_requires_explicit_declaration(self):
        table = table_at(self.work)
        self.assertFalse(recipes.available(table, "calendar"))
        with self.assertRaisesRegex(ValueError, "time column"):
            table_at(self.work, block_rows=4)
        for x in (False, 1, 0, -2, 1.5, "12"):
            with self.assertRaises(ValueError):
                table_at(self.work, clock=True, period_rows=x)

    def test_calendar_repeats_and_uses_physical_time(self):
        table = table_at(self.work, clock=True)
        table.validate(dict(family="calendar"))
        vals = recipes._calendar(table.fit, "date", (1, 7))
        self.assertEqual(vals.shape, (480, 9))
        np.testing.assert_allclose(vals[0, 1:], vals[168, 1:], atol=1e-10)
        self.assertAlmostEqual(vals[168, 0]-vals[0, 0], 7)
        self.assertTrue(np.isfinite(table.evaluate(dict(family="calendar"))))

    def test_season_profile_cycles_and_damping(self):
        y = np.tile([5., 6., 7., 8.], 7)
        np.testing.assert_allclose(recipes.damped_profile(y, 10, 4), np.resize(y[:4], 10))
        y[-1] += 7
        forecast = recipes.damped_profile(y, 5, 4)
        self.assertAlmostEqual(forecast[0], 5 + 6*np.exp(-.25))
        self.assertLess(forecast[4], forecast[0])

    def test_temporal_history_must_be_contiguous(self):
        table = table_at(self.work, clock=True, period_rows=24)
        recipe = table.validate(dict(family="seasonal_damped"))
        self.assertTrue(np.isfinite(table.evaluate(recipe)))
        with self.assertRaisesRegex(ValueError, "regularly spaced"):
            table.predict(recipe, table.fit, table.dev.iloc[1:])

    def test_high_dimensional_and_small_autofit_guards(self):
        table = table_at(self.work, binary=True)
        table.cols = list(map(str, range(80)))
        self.assertFalse(recipes.available(table, "sparse_pairs"))
        table.fit = table.fit.iloc[:100]
        self.assertEqual(list(recipes.candidates(table)), [])

    def test_group_column_is_metadata(self):
        table = table_at(self.work, group=True)
        self.assertNotIn("patient", table.cols)
        self.assertNotIn("patient", str(table.profile()))
        table.submit(dict(family="linear"))
        self.assertFalse(recipes.available(table, "sparse_linear"))

    def test_mixed_id_collision_and_missing_groups(self):
        for name in ("id", "patient"):
            def sneak(a, b, c):
                c[name] = c[name].astype(str)
                c.loc[c.index[0], name] = " 0 "
                c.loc[c.index[1], name] = "xyz"
            with self.assertRaisesRegex(ValueError, "unique IDs|group occurs"):
                table_at(self.work, group=True, mutate=sneak)
        def empty(a, b, c):
            c["patient"] = "   "
        with self.assertRaisesRegex(ValueError, "Missing"):
            table_at(self.work, group=True, mutate=empty)

    def test_non_numeric_dates_overlap_and_embargo(self):
        def change(value):
            def mutate(a, b, c):
                c.loc[c.index[0], "date"] = b.date.iloc[-1] if value == "same" else value
            return mutate
        for value in ("same", "20200205", 15700000, "not-a-date", "2030-01-01T00:00:00Z"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                table_at(self.work, clock=True, mutate=change(value))
        with self.assertRaisesRegex(ValueError, "embargo"):
            table_at(self.work, clock=True, embargo_seconds=3601)
        table_at(self.work, clock=True, embargo_seconds=3600)

    def test_invalid_labels(self):
        def mutate(a, b, c):
            b["y"] = 1.
        with self.assertRaisesRegex(ValueError, "two classes"):
            table_at(self.work, binary=True, mutate=mutate)
        def inf(a, b, c):
            a.loc[1, "y"] = np.inf
        with self.assertRaisesRegex(ValueError, "labels"):
            table_at(self.work, mutate=inf)

    def test_cluster_and_block_intervals(self):
        for spec, method in [({"group": True}, "paired_cluster_bootstrap"),
                             ({"clock": True, "block_rows": 6}, "paired_circular_block_bootstrap")]:
            table = table_at(self.work, **spec)
            y = table.dev.y.to_numpy()
            ci = dependent_interval(table, y, y-2, 20)
            self.assertEqual(ci["method"], method)
            self.assertEqual(ci["resamples"], 1000)
            np.testing.assert_allclose([ci["low"], ci["high"]], 2.)
            self.assertEqual(dependent_interval(table, y, y-2, .5)["reason"], "bootstrap_budget")

    def test_no_implicit_iid(self):
        table = table_at(self.work, clock=True)
        y = table.dev.y.to_numpy()
        self.assertEqual(table.paired_interval(y, y-1, 25)["reason"], "non_iid_dev")
        table.spec["block_rows"] = 14
        self.assertEqual(table.paired_interval(y, y-1, 25)["reason"], "few_blocks")

    def test_auc_guard(self):
        for p in (0., 1.):
            ci = auc_sensitivity(p, p, 34)
            self.assertTrue(ci["sparse_errors"])
            self.assertLess(ci["low"], 0)
            self.assertGreater(ci["high"], 0)
            self.assertAlmostEqual(ci["high"], 1 - 80**(-1/34))
        a, b = auc_sensitivity(.8, .35, 44), auc_sensitivity(.35, .8, 44)
        self.assertAlmostEqual(a["low"], -b["high"])
        self.assertAlmostEqual(a["high"], -b["low"])
        for args in ((1.2, .9, 2), (.9, .8, 0), (.1, .2, True), (.1, np.nan, 3)):
            with self.assertRaises(ValueError):
                auc_sensitivity(*args)

    def test_cache_scoped_to_validation(self):
        table = table_at(self.work)
        fits = DevelopmentFits(table)
        a,b = dict(family="linear"), dict(family="boosting", depth=3)
        p,_ = fits.predict(dict(family="blend", members=[a,b]))
        u,_ = fits.predict(dict(a, strength=1.))
        v,_ = fits.predict(b)
        np.testing.assert_array_equal(p, .5*u + .5*v)
        self.assertEqual((fits.fits, fits.hits), (2, 2))
        with patch.object(table, "predict", wraps=table.predict) as fn:
            table.submit(a)
            self.assertEqual(len(fn.call_args.args[1]), 600)
        self.assertFalse(DevelopmentFits(table).cache)

    def test_prediction_limit_and_selected_vector(self):
        table = table_at(self.work)
        a,b = dict(family="linear"), dict(family="trees")
        t = [dict(id=1, recipe=a, score=1.),dict(id=3, recipe=b, score=2.)]
        pred = {1: np.ones(120), 3: np.zeros(120)}
        best = dict(family="blend", members=[a,b], weight=.3)
        np.testing.assert_array_equal(selection_prediction(best,t,pred), np.full(120,.3))
        data = save_predictions(table,t,best,pred)
        self.assertEqual(data["trial_ids"], [1,3])
        with np.load(self.work / data["path"], allow_pickle=False) as archive:
            self.assertEqual(sorted(archive.files), ["selected","t1","t3"])
        large = np.broadcast_to(np.float64(1), (10_000_000,))
        self.assertEqual(save_predictions(table,t,a,{1:large})["reason"], "prediction_size_limit")
