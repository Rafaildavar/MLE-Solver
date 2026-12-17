"""Local training tools for binary classification and tabular regression."""

import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from functools import partial

import recipes
import sampling


FAMILIES = ("linear", "polynomial", "rbf", "boosting", "trees")


class Table:
    def __init__(self, work, spec):
        self.work, self.spec = work, spec
        self.target, self.seed = spec["target"], spec["seed"]
        if spec["metric"] not in ("auc", "rmse"):
            raise ValueError("Supported tabular metrics are auc and rmse")
        self.binary = spec["metric"] == "auc"
        # A mixed type in a single CSV must not let an ID or group cross the split.
        group = spec.get("group_column")
        key_types = {spec["id"]: "string"}
        if isinstance(group, str):
            key_types[group] = "string"
        self.fit, self.dev, self.test = [
            pd.read_csv(work / f"{s}.csv", dtype=key_types).set_index(spec["id"]) for s in ("fit", "dev", "test")
        ]
        self.cols = list(self.test.columns)
        if self.target in self.cols or any(
            set(df) != set(self.cols + [self.target]) for df in (self.fit, self.dev)
        ):
            raise ValueError("Feature/target columns differ across partitions")
        ids = self.fit.index.append([self.dev.index, self.test.index])
        if ids.hasnans or not ids.str.strip().is_unique or (ids.str.strip() == "").any():
            raise ValueError("Partitions require disjoint unique IDs")
        if not all(len(part) for part in (self.fit, self.dev, self.test)):
            raise ValueError("Expected three nonempty partitions")
        for data in (self.fit, self.dev):
            if not np.isfinite(data[self.target].to_numpy(dtype=float)).all():
                raise ValueError("Non-finite training or development labels")
        if self.binary:
            classes = set(self.fit[self.target])
            if len(classes) != 2 or set(self.dev[self.target]) != classes:
                raise ValueError("AUC needs the same two classes on fit and dev")
        sampling.check_partitions(self)
        self.numeric = list(self.fit[self.cols].select_dtypes("number").columns)
        self.cat = [c for c in self.cols if c not in self.numeric]

    def profile(self):
        # Only schema and aggregate statistics leave this process.
        data = self.fit[self.cols]
        correlations = self.fit[self.numeric].corrwith(self.fit[self.target]).dropna()
        return {
            "metric": self.spec["metric"],
            "rows": [len(self.fit), len(self.dev), len(self.test)],
            "numeric_features": self.numeric,
            "categorical_features": self.cat,
            "missing_fit": {str(k): int(v) for k, v in data.isna().sum().items() if v},
            "fit_correlations_with_target": correlations.round(3).to_dict(),
        }

    def validate(self, recipe):
        if isinstance(recipe, dict) and recipe.get("family") == "blend":
            members = recipe.get("members")
            if set(recipe) - {"family", "members", "weight"} or not isinstance(members, list) or len(members) != 2:
                raise ValueError("A blend requires exactly two base recipes")
            parsed = {"family": "blend", "members": [self.validate_candidate(member) for member in members]}
            if "weight" in recipe:
                if type(recipe["weight"]) not in (int, float) or not 0 < recipe["weight"] < 1:
                    raise ValueError("Invalid blend weight")
                parsed["weight"] = recipe["weight"]
            return parsed
        return self.validate_candidate(recipe)

    def validate_candidate(self, recipe):
        if not isinstance(recipe, dict) or set(recipe) - {
            "family",
            "degree",
            "top_k",
            "strength",
            "depth",
        }:
            raise ValueError("Unexpected recipe fields")
        family = recipe.get("family")
        if family in recipes.FAMILIES:
            if set(recipe) != {"family"} or not recipes.available(self, family):
                raise ValueError(f"{family} takes no parameters and requires a compatible data profile")
            return {"family": family}
        if family in ("sparse_poly", "catboost", "linear_missing", "linear_wide"):
            if set(recipe) != {"family"}:
                raise ValueError(f"{family} takes no parameters")
            if family == "sparse_poly" and (self.binary or self.cat):
                raise ValueError("sparse_poly requires numeric regression")
            if family == "catboost" and not self.cat:
                raise ValueError("catboost requires categorical features")
            if family == "linear_missing" and not self.has_numeric_missing():
                raise ValueError("linear_missing requires missing numeric values on fit")
            if family == "linear_wide" and not self.can_widen_categories():
                raise ValueError("linear_wide needs repeated high-cardinality levels within the AUC matrix budget")
            return {"family": family}
        if family not in FAMILIES:
            raise ValueError("Unknown model family")
        cleaned = {"family": family}
        allowed = {
            "degree": ({2, 3, 4}, ("polynomial",)),
            "depth": ({2, 3, 4, 5, 6}, ("boosting", "trees")),
            "top_k": (set(range(1, len(self.cols) + 1)), FAMILIES),
        }
        for name, (values, families) in allowed.items():
            if name in recipe:
                if (
                    family not in families
                    or type(recipe[name]) is not int
                    or recipe[name] not in values
                ):
                    raise ValueError(f"Invalid {name} for {family}")
                cleaned[name] = recipe[name]
        if "strength" in recipe:
            v = recipe["strength"]
            if (
                family not in ("linear", "rbf", "polynomial")
                or type(v) not in (int, float)
                or not 0.001 <= v <= 1000
            ):
                raise ValueError("strength must be between 0.001 and 1000 for a linear head")
            cleaned["strength"] = float(v)
        return cleaned

    def has_numeric_missing(self):
        return bool(self.numeric and self.fit[self.numeric].isna().any().any())

    def can_widen_categories(self):
        """Bound each dense design, even if refitting exposes entirely new categories."""
        if not self.binary or not self.cat:
            return False
        width = len(self.numeric) + 128 * len(self.cat)
        if width > 4096 or width * max(len(self.fit) + len(self.dev), len(self.test)) > 5_000_000:
            return False
        return any(24 < self.fit[c].nunique() <= self.fit[c].count() // 5 for c in self.cat)

    @staticmethod
    def recipe_key(recipe):
        if recipe["family"] == "blend":
            first, second = map(Table.recipe_key, recipe["members"])
            weight = recipe.get("weight", 0.5)
            if second < first:
                first, second, weight = second, first, 1 - weight
            # Reversing the member order can introduce a rounding error in 1 - w.
            return ("blend", first, second, round(weight, 14))
        effective = dict(recipe)
        defaults = {"strength": 1.0, "degree": 2, "depth": 4}
        for key, default in defaults.items():
            if key == "depth" and recipe["family"] != "boosting":
                continue
            if effective.get(key) == default:
                del effective[key]
        return tuple(sorted(effective.items()))

    def pipeline(self, recipe, train):
        family = recipe["family"]
        category_limit = 128 if family == "linear_wide" else 24
        prep = ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True,
                                      add_indicator=family == "linear_missing"),
                        StandardScaler()
                    ),
                    self.numeric,
                ),
                (
                    "cat",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        OneHotEncoder(handle_unknown="ignore", max_categories=category_limit, sparse_output=False),
                    ),
                    self.cat,
                ),
            ]
        )
        steps = [prep]
        width = len(self.numeric) + sum(min(category_limit, max(1, train[c].nunique())) for c in self.cat)
        if "top_k" in recipe:
            width = min(width, recipe["top_k"])
            func = mutual_info_classif if self.binary else mutual_info_regression
            steps.append(SelectKBest(partial(func, random_state=self.seed), k=width))
        if family in ("polynomial", "sparse_poly"):
            degree = 4 if family == "sparse_poly" else recipe.get("degree", 2)
            output_width = math.comb(width + degree, degree) - 1
            if output_width > 4096 or output_width * len(train) > 16_000_000:
                raise ValueError("Polynomial expansion too large; use a smaller top_k or degree")
            steps.extend([PolynomialFeatures(degree, include_bias=False), StandardScaler()])
            if family == "sparse_poly":
                from sklearn.compose import TransformedTargetRegressor
                from sklearn.linear_model import Lasso

                # Standardize both axes so the fixed penalty is invariant to target units.
                alpha = 0.1 * math.sqrt(2 * math.log(output_width) / len(train))
                model = TransformedTargetRegressor(
                    regressor=Lasso(alpha=alpha, max_iter=3000), transformer=StandardScaler()
                )
                return make_pipeline(*steps, model)
        if family == "rbf":
            steps.extend(
                [
                    Nystroem(
                        gamma=1 / max(width, 1),
                        n_components=min(240, len(train)),
                        random_state=self.seed,
                    ),
                    StandardScaler(),
                ]
            )
        if family in ("linear", "linear_missing", "linear_wide", "polynomial", "rbf"):
            penalty = recipe.get("strength", 1)
            model = (
                LogisticRegression(C=1 / penalty, max_iter=800) if self.binary else Ridge(alpha=penalty)
            )
        elif family == "boosting":
            cls = HistGradientBoostingClassifier if self.binary else HistGradientBoostingRegressor
            model = cls(
                max_iter=180, max_leaf_nodes=2 ** recipe.get("depth", 4), random_state=self.seed
            )
        else:
            cls = ExtraTreesClassifier if self.binary else ExtraTreesRegressor
            model = cls(
                n_estimators=100, max_depth=recipe.get("depth"), random_state=self.seed, n_jobs=1
            )
        return make_pipeline(*steps, model)

    def refit_alternatives(self, trials):
        polynomials = [t["recipe"] for t in trials if t["recipe"]["family"] == "polynomial"]
        if not polynomials:
            return
        train = pd.concat([self.fit[self.cat], self.dev[self.cat]])
        for recipe in polynomials:
            original = recipe.get("degree", 2)
            for degree in range(original, 1, -1):
                candidate = dict(recipe, degree=degree)
                try:
                    self.pipeline(candidate, train)
                except ValueError:
                    continue
                if degree < original:
                    yield candidate
                break

    def native_categories(self, train, x):
        """Keep categories intact, including rare, missing and previously unseen levels."""
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor, CatBoostError
        except (ImportError, OSError, ValueError, RuntimeWarning) as exc:
            # Binary-incompatible extensions can raise ValueError at import, or a
            # RuntimeWarning promoted to an exception by the caller's warning filter.
            raise ValueError(f"Optional CatBoost import failed ({type(exc).__name__}): {exc}") from exc

        def inputs(frame):
            result = frame[self.cols].copy()
            for column in self.cat:
                # The prefix distinguishes a missing category from a literal sentinel.
                result[column] = ("v:" + result[column].astype("string")).fillna("missing").astype(str)
            return result

        cls = CatBoostClassifier if self.binary else CatBoostRegressor
        model = cls(iterations=200, depth=6, learning_rate=0.08, random_seed=self.seed,
                    verbose=False, thread_count=1, allow_writing_files=False, cat_features=self.cat)
        try:
            model.fit(inputs(train), train[self.target])
            test = inputs(x)
            return (model.predict_proba(test, thread_count=1)[:, 1] if self.binary
                    else model.predict(test, thread_count=1))
        except CatBoostError as exc:
            raise ValueError("CatBoost could not fit or predict this recipe") from exc

    def predict(self, recipe, train, x):
        if recipe["family"] == "blend":
            first, second = recipe["members"]
            weight = recipe.get("weight", 0.5)
            return self.predict(first, train, x) * weight + self.predict(second, train, x) * (1 - weight)
        if recipe["family"] in recipes.FAMILIES:
            pred = recipes.predict(self, recipe["family"], train, x)
        elif recipe["family"] == "catboost":
            pred = self.native_categories(train, x)
        else:
            model = self.pipeline(recipe, train).fit(train[self.cols], train[self.target])
            pred = model.predict_proba(x)[:, 1] if self.binary else model.predict(x)
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite predictions")
        return pred

    def score(self, y, pred):
        score = float(roc_auc_score(y, pred) if self.binary else mean_squared_error(y, pred) ** 0.5)
        if not math.isfinite(score):
            raise ValueError("Non-finite development score")
        return score

    def evaluate(self, recipe):
        return self.score(self.dev[self.target], self.predict(recipe, self.fit, self.dev[self.cols]))

    def select_submission(self, trials, predictions, remaining_s):
        best = (max if self.binary else min)(trials, key=lambda trial: trial["score"])
        base = predictions[best["id"]]
        y = self.dev[self.target].to_numpy()
        audit = {"single_id": best["id"], "single_score": best["score"], "comparisons": []}
        selected, score = best["recipe"], best["score"]
        # A declared pair is a complete candidate. Never emit a nested blend.
        if selected["family"] == "blend":
            return selected, score, audit
        if len(trials) < 2 or len(y) < 8 or (self.binary and min(np.unique(y, return_counts=True)[1]) < 4):
            return selected, score, audit
        halves = train_test_split(np.arange(len(y)), test_size=0.5, random_state=self.seed,
                                  stratify=y if self.binary else None)
        references = [self.score(y[h], base[h]) for h in halves]
        direction = 1 if self.binary else -1
        for other in trials:
            if other is best or other["recipe"]["family"] == "blend":
                continue
            # Full refits include dev and need headroom before the caller's deadline.
            estimate = 2 * (best["fit_s"] + other["fit_s"]) + 2
            weights = [0.5, 0.75]
            if not self.binary and estimate < remaining_s:
                partner = predictions[other["id"]]
                difference = base - partner
                norm = float(difference @ difference)
                if norm > 0:
                    optimum = float((y - partner) @ difference / norm)
                    if 0 < optimum < 1 and optimum not in weights:
                        weights.append(optimum)
            for weight in weights:
                check = {"weight": weight, "partner_id": other["id"], "estimated_refit_s": estimate}
                audit["comparisons"].append(check)
                if estimate >= remaining_s:
                    check["decision"] = "refit_budget"
                    continue
                blend = weight * base + (1 - weight) * predictions[other["id"]]
                candidate = self.score(y, blend)
                gains = [direction * (self.score(y[h], blend[h]) - reference)
                         for h, reference in zip(halves, references)]
                check.update(dev_score=candidate, half_gains=gains)
                eligible = min(gains) > 1e-12 and direction * (candidate - best["score"]) > 1e-12
                check["decision"] = "eligible" if eligible else "insufficient_gain"
                if eligible and direction * (candidate - score) > 1e-12:
                    selected = {"family": "blend", "members": [best["recipe"], other["recipe"]]}
                    if weight != 0.5:
                        selected["weight"] = weight
                    score = candidate
                    audit["partner_id"] = other["id"]
        return selected, score, audit

    def paired_interval(self, method, control, remaining_s):
        """Conditional uncertainty for two fixed predictions on the declared dev units."""
        if getattr(self, "spec", {}).get("dev_sampling", "iid") != "iid":
            return sampling.dependent_interval(self, method, control, remaining_s)
        y = self.dev[self.target].to_numpy()
        if len(y) < 20:
            return {"status": "unavailable", "reason": "small_dev"}
        if len(y) > 10_000 or remaining_s < 5:
            return {"status": "unavailable", "reason": "bootstrap_budget"}
        rng = np.random.default_rng(self.seed)
        n = len(y)
        draws = 1000
        if self.binary:
            from scipy.stats import rankdata

            labels, index, counts = np.unique(y, return_inverse=True, return_counts=True)
            if len(labels) != 2 or min(counts) < 5:
                return {"status": "unavailable", "reason": "small_class"}
            neg, pos = (np.flatnonzero(index == k) for k in (0, 1))

            def draw(size):
                return np.concatenate([rng.choice(g, (size, len(g))) for g in (neg, pos)], axis=1)

            def score(pred, idx):
                ranks = rankdata(pred[idx], axis=1, method="average")
                # Positive-class rows are last after stratified resampling.
                return ((ranks[:, len(neg):].sum(axis=1) - len(pos) * (len(pos) + 1) / 2)
                        / (len(neg) * len(pos)))
        else:
            def draw(size):
                return rng.integers(0, n, size=(size, n))

            def score(pred, idx):
                return -np.sqrt(((pred[idx] - y[idx]) ** 2).mean(axis=1))

        samples = []
        batch = min(100, 100_000 // n)
        for start in range(0, draws, batch):
            rows = draw(min(batch, draws - start))
            samples.extend(score(method, rows) - score(control, rows))
        low, high = np.percentile(samples, [2.5, 97.5])
        result = {"status": "estimated", "split": "development", "level": 0.95,
                "method": "paired_percentile_bootstrap", "stratified": self.binary,
                "assumption": "Independent dev rows, conditional on both fitted recipes. No selection adjustment.",
                "seed": self.seed, "resamples": draws, "batch": batch, "rows": n,
                "low": float(low), "high": float(high)}
        if self.binary:
            result["conservative"] = sampling.auc_sensitivity(
                self.score(y, method), self.score(y, control), int(min(counts)))
        return result

    def submit(self, recipe):
        pred = self.predict(recipe, pd.concat([self.fit, self.dev]), self.test)
        tmp = self.work / "submission.partial"
        pd.DataFrame({self.target: pred}, index=self.test.index).to_csv(tmp)
        tmp.replace(self.work / "submission.csv")
