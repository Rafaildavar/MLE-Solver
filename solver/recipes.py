"""Bounded additions to the tabular portfolio. All fitted quantities come from train."""
import math

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LassoCV, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler, TargetEncoder


FAMILIES = ("additive_spline", "log_mean", "sparse_linear", "huber",
            "gaussian_nb", "sparse_pairs", "impact", "category_ridge", "calendar", "seasonal_damped")
AUTOMATIC = FAMILIES


def available(table, family):
    """Keep enough space for a full refit and prediction. No dev labels or scores here."""
    n, p = len(table.fit), len(table.cols)
    rows = max(n + len(table.dev), len(table.test))
    if family not in FAMILIES or not p or n < 20 or p > 512 or rows * p > 4_000_000:
        return False
    sampling = table.spec.get("dev_sampling", "iid")
    if family == "seasonal_damped":
        period = table.spec.get("period_rows")
        return (not table.binary and sampling in ("time_series", "temporal")
                and table.spec.get("time_column") in table.cols and type(period) is int
                and 2 <= period <= 4096 and 7 * period <= n)
    if family == "calendar":
        return (not table.binary and sampling in ("time_series", "temporal")
                and table.cat == [table.spec.get("time_column")] and (p + 8) * rows <= 3_000_000)
    if family in ("impact", "category_ridge"):
        if family == "category_ridge" and p * rows > 1_500_000:
            return False
        splits = ("iid",) if family == "impact" else ("iid", "grouped")
        return (not table.binary and sampling in splits and 0 < len(table.cat) <= 64
                and any(24 < table.fit[c].nunique() <= table.fit[c].count() // 3 for c in table.cat))
    if table.cat:
        return False
    if family == "gaussian_nb":
        return table.binary
    if family == "sparse_pairs":
        width = p + math.comb(p, 2)
        return table.binary and 2 <= p and width <= 2048 and width * rows <= 3_000_000
    if table.binary:
        return False
    if family == "log_mean":
        return bool((table.fit[table.target] > 0).all())
    if family == "additive_spline":
        return p * 9 * rows <= 3_000_000 and p <= 64
    if family == "sparse_linear":
        return sampling == "iid" and rows * p <= 1_000_000
    return family == "huber" and p <= 128 and p * rows <= 1_000_000


def candidates(table):
    """Restrict speculative local fits. Cards may explicitly request any eligible family."""
    n, p = len(table.fit), len(table.cols)
    sampling = table.spec.get("dev_sampling", "iid")
    if n < 200 or n > 25_000:
        return
    for family in AUTOMATIC:
        if sampling != "iid" and family not in ("calendar", "seasonal_damped", "category_ridge"):
            continue
        if not available(table, family):
            continue
        if family == "sparse_linear" and p < 25:
            continue
        if family == "additive_spline" and n < max(400, 24 * p):
            continue
        if family == "sparse_pairs" and n < max(400, 10 * p):
            continue
        if family == "huber":
            y = table.fit[table.target]
            q1, q3 = y.quantile([.25, .75])
            if not ((y < q1 - 3 * (q3 - q1)) | (y > q3 + 3 * (q3 - q1))).any():
                continue
        yield family, {"family": family}


def timestamps(df, column):
    values = df[column]
    if not values.astype("string").str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", na=False).all():
        raise ValueError("Expected ISO calendar dates, optionally with time")
    when = pd.to_datetime(values, utc=True, errors="raise")
    if when.isna().any():
        raise ValueError("Missing calendar date")
    return when


def _calendar(df, column, periods):
    when = timestamps(df, column)
    t = ((when - pd.Timestamp("2000-01-01", tz="UTC")) / pd.Timedelta(days=1)).to_numpy()
    columns = [t]
    for period in periods:
        for harmonic in (1, 2):
            angle = 2 * np.pi * t * harmonic / period
            columns.extend([np.sin(angle), np.cos(angle)])
    return np.column_stack(columns)


def damped_profile(y, horizon, period):
    """Forecast each phase by its recent mean and decay a local level offset over one cycle."""
    history = y[-7 * period:].reshape(7, period)
    profile = history.mean(axis=0)
    window = max(1, period // 4)
    offset = (history[-1, -window:] - profile[-window:]).mean()
    steps = np.arange(horizon)
    return profile[steps % period] + offset * np.exp(-(steps + 1) / period)


def predict(table, family, train, x):
    """Produce predictions from fit alone at validation and fit+dev at final refit."""
    y = train[table.target].to_numpy(dtype=float)
    if family == "seasonal_damped":
        time_col = table.spec["time_column"]
        when = pd.concat([timestamps(train, time_col), timestamps(x, time_col)])
        if not when.is_monotonic_increasing or not when.is_unique or when.diff().dropna().nunique() != 1:
            raise ValueError("seasonal_damped requires regularly spaced, strictly ordered dates")
        return damped_profile(y, len(x), table.spec["period_rows"])
    a, b = [], []
    if table.numeric:
        fill = SimpleImputer(strategy="median", keep_empty_features=True)
        a.append(fill.fit_transform(train[table.numeric]))
        b.append(fill.transform(x[table.numeric]))
    if family in ("impact", "category_ridge"):
        def levels(df):
            return ("v:" + df[table.cat].astype("string")).fillna("missing").astype(str)
        if family == "category_ridge":
            # Keep all observed levels. The matrix stores one nonzero per categorical field per row.
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            left = enc.fit_transform(levels(train))
            right = enc.transform(levels(x))
            if table.numeric:
                standard = StandardScaler()
                left = sparse.hstack([standard.fit_transform(a[0]), left], format="csr")
                right = sparse.hstack([standard.transform(b[0]), right], format="csr")
            return Ridge(solver="lsqr", tol=1e-8, max_iter=800).fit(left, y).predict(right)
        # fit_transform encodes each training row out of fold. transform uses train only.
        enc = TargetEncoder(target_type="continuous", smooth=2., cv=5, shuffle=True, random_state=table.seed)
        a.append(enc.fit_transform(levels(train), y))
        b.append(enc.transform(levels(x)))
    if family == "calendar":
        column = table.spec["time_column"]
        dates = timestamps(train, column)
        periods = (1, 7) if dates.max() - dates.min() < pd.Timedelta(days=90) else (7, 365.25)
        a.append(_calendar(train, column, periods))
        b.append(_calendar(x, column, periods))
    scale = StandardScaler()
    A = scale.fit_transform(np.column_stack(a))
    B = scale.transform(np.column_stack(b))
    if family == "log_mean":
        if np.any(y <= 0):
            raise ValueError("log_mean requires positive training labels")
        log_y = np.log(y)
        reg = Ridge().fit(A, log_y)
        # Estimates the arithmetic mean under a common multiplicative residual law.
        with np.errstate(over="ignore", invalid="ignore"):
            factor = np.exp(log_y - reg.predict(A)).mean()
            return np.exp(reg.predict(B)) * factor
    if family == "additive_spline":
        model = make_pipeline(SplineTransformer(n_knots=8, degree=3, include_bias=False),
                              StandardScaler(), Ridge(alpha=2.))
    elif family == "sparse_linear":
        model = TransformedTargetRegressor(
            regressor=LassoCV(alphas=np.logspace(-.5, -3, 32), cv=5, max_iter=5000, n_jobs=1),
            transformer=StandardScaler())
    elif family == "huber":
        model = TransformedTargetRegressor(regressor=HuberRegressor(max_iter=400), transformer=StandardScaler())
    elif family == "gaussian_nb":
        model = GaussianNB()
    elif family == "sparse_pairs":
        model = make_pipeline(PolynomialFeatures(2, interaction_only=True, include_bias=False),
                              StandardScaler(), LogisticRegression(
                                  C=2 / math.sqrt(len(y)), solver="liblinear", penalty="l1",
                                  random_state=table.seed, max_iter=800))
    elif family in ("impact", "calendar"):
        model = Ridge()
    else:
        raise ValueError("Unknown extension recipe")
    model.fit(A, y)
    return model.predict_proba(B)[:, 1] if table.binary else model.predict(B)
