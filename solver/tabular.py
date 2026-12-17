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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from functools import partial


FAMILIES = ("linear", "polynomial", "rbf", "boosting", "trees")


class Table:
    def __init__(self, work, spec):
        self.work, self.spec = work, spec
        self.target, self.seed = spec["target"], spec["seed"]
        if spec["metric"] not in ("auc", "rmse"):
            raise ValueError("Supported tabular metrics are auc and rmse")
        self.binary = spec["metric"] == "auc"
        self.fit, self.dev, self.test = [
            pd.read_csv(work / f"{s}.csv").set_index(spec["id"]) for s in ("fit", "dev", "test")
        ]
        self.cols = list(self.test.columns)
        if self.target in self.cols or any(
            set(df) != set(self.cols + [self.target]) for df in (self.fit, self.dev)
        ):
            raise ValueError("Feature/target columns differ across partitions")
        ids = self.fit.index.append([self.dev.index, self.test.index])
        if ids.hasnans or not ids.is_unique:
            raise ValueError("Partitions require disjoint unique IDs")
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
        if not isinstance(recipe, dict) or set(recipe) - {
            "family",
            "degree",
            "top_k",
            "strength",
            "depth",
        }:
            raise ValueError("Unexpected recipe fields")
        family = recipe.get("family")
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

    def pipeline(self, recipe, train):
        family = recipe["family"]
        prep = ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
                    ),
                    self.numeric,
                ),
                (
                    "cat",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        OneHotEncoder(handle_unknown="ignore", max_categories=24, sparse_output=False),
                    ),
                    self.cat,
                ),
            ]
        )
        steps = [prep]
        width = len(self.numeric) + sum(min(24, max(1, train[c].nunique())) for c in self.cat)
        if "top_k" in recipe:
            width = min(width, recipe["top_k"])
            func = mutual_info_classif if self.binary else mutual_info_regression
            steps.append(SelectKBest(partial(func, random_state=self.seed), k=width))
        if family == "polynomial":
            degree = recipe.get("degree", 2)
            output_width = math.comb(width + degree, degree) - 1
            if output_width > 4096 or output_width * len(train) > 16_000_000:
                raise ValueError("Polynomial expansion too large; use a smaller top_k or degree")
            steps.extend([PolynomialFeatures(degree, include_bias=False), StandardScaler()])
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
        if family in ("linear", "polynomial", "rbf"):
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

    def predict(self, recipe, train, x):
        model = self.pipeline(recipe, train).fit(train[self.cols], train[self.target])
        pred = model.predict_proba(x)[:, 1] if self.binary else model.predict(x)
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite predictions")
        return pred

    def evaluate(self, recipe):
        pred = self.predict(recipe, self.fit, self.dev[self.cols])
        return float(
            roc_auc_score(self.dev[self.target], pred)
            if self.binary
            else mean_squared_error(self.dev[self.target], pred) ** 0.5
        )

    def submit(self, recipe):
        pred = self.predict(recipe, pd.concat([self.fit, self.dev]), self.test)
        tmp = self.work / "submission.partial"
        pd.DataFrame({self.target: pred}, index=self.test.index).to_csv(tmp)
        tmp.replace(self.work / "submission.csv")
