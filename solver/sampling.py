"""Check declared split units and quantify uncertainty conditional on fixed dev predictions."""
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from recipes import timestamps

TEMPORAL = ("temporal", "time_series")


def check_partitions(table):
    spec = table.spec
    kind = spec.get("dev_sampling", "iid")
    group, clock = spec.get("group_column"), spec.get("time_column")
    parts = (table.fit, table.dev, table.test)
    for column in (group, clock):
        if column is not None and (not isinstance(column, str) or column not in table.cols):
            raise ValueError("Declared split column missing from the feature tables")
    if group is not None:
        if kind != "grouped":
            raise ValueError("Use grouped sampling with group_column")
        groups = [part[group].astype("string").str.strip() for part in parts]
        if any(s.isna().any() or (s == "").any() for s in groups):
            raise ValueError("Missing partition group")
        seen = set()
        for part, s in zip(parts, groups):
            part[group] = s
            current = set(s)
            if seen & current:
                raise ValueError("A group occurs in multiple partitions")
            seen.update(current)
        # Group identifiers are split metadata, not covariates.
        table.cols.remove(group)
        if not table.cols:
            raise ValueError("The group key cannot be the only feature")
    if clock is not None:
        if kind not in TEMPORAL:
            raise ValueError("Use temporal sampling with time_column")
        gap = spec.get("embargo_seconds", 0)
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
            raise ValueError("Invalid temporal embargo")
        end = None
        for part in parts:
            dates = timestamps(part, clock)
            if dates.empty or not dates.is_monotonic_increasing:
                raise ValueError("Temporal partition is not ordered")
            if end is not None and (dates.iloc[0] <= end or (dates.iloc[0] - end).total_seconds() < gap):
                raise ValueError("Overlapping temporal partitions or insufficient embargo")
            end = dates.iloc[-1]
    if "block_rows" in spec:
        block = spec["block_rows"]
        if clock is None or type(block) is not int or block < 2:
            raise ValueError("Block sampling requires a time column and a block length of at least two rows")
    if "embargo_seconds" in spec and clock is None:
        raise ValueError("A temporal embargo needs a time column")
    if "period_rows" in spec:
        period = spec["period_rows"]
        if clock is None or type(period) is not int or period < 2:
            raise ValueError("A declared period needs a time column and at least two rows")


def dependent_interval(table, method, control, remaining_s):
    """Paired whole-cluster or circular moving-block resampling. Never fall back to row IID."""
    spec, dev = table.spec, table.dev
    n = len(dev)
    kind = spec["dev_sampling"]
    grouped = kind == "grouped" and spec.get("group_column") is not None
    blocked = kind in TEMPORAL and spec.get("block_rows") is not None
    if not (grouped or blocked):
        return {"status": "unavailable", "reason": "non_iid_dev"}
    if n < 20:
        return {"status": "unavailable", "reason": "small_dev"}
    if n > 10_000 or remaining_s < 5:
        return {"status": "unavailable", "reason": "bootstrap_budget"}
    rng = np.random.default_rng(table.seed)
    if grouped:
        labels, keys = pd.factorize(dev[spec["group_column"]], sort=False)
        groups = len(keys)
        if groups < 10:
            return {"status": "unavailable", "reason": "few_groups", "groups": groups}
        order = np.argsort(labels, kind="stable")
        chunks = np.split(order, np.cumsum(np.bincount(labels))[:-1])
        def sample():
            return np.concatenate([chunks[j] for j in rng.integers(groups, size=groups)])
        options = dict(method="paired_cluster_bootstrap", groups=groups, group_column=spec["group_column"],
                       assumption="Independent development groups. Whole groups resampled with replacement.")
    else:
        length = spec["block_rows"]
        if n // length < 10:
            return {"status": "unavailable", "reason": "few_blocks", "block_rows": length}
        def sample():
            starts = rng.integers(n, size=math.ceil(n / length))
            return ((starts[:, None] + np.arange(length)) % n).ravel()[:n]
        options = dict(method="paired_circular_block_bootstrap", block_rows=length,
                       assumption="Ordered, approximately stationary dev rows. Blocks can wrap. Does not correct drift.")
    y = dev[table.target].to_numpy()
    if table.binary:
        _, y = np.unique(y, return_inverse=True)
        def score(pred, idx):
            pos = y[idx] == 1
            m = int(pos.sum())
            if not 0 < m < len(idx):
                return np.nan
            ranks = rankdata(pred[idx], method="average")
            return (ranks[pos].sum() - m * (m + 1) / 2) / (m * (len(idx) - m))
    else:
        def score(pred, idx):
            return -np.sqrt(((pred[idx] - y[idx]) ** 2).mean())
    gains = []
    for _ in range(1000):
        idx = sample()
        delta = score(method, idx) - score(control, idx)
        if math.isfinite(delta):
            gains.append(delta)
    if len(gains) < 950:
        return {"status": "unavailable", "reason": "few_valid_resamples", "valid": len(gains)}
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return dict(status="estimated", split="development", level=.95, seed=table.seed,
                rows=n, attempts=1000, resamples=len(gains), low=float(lo), high=float(hi),
                conditional="Fixed predictions. No correction for model selection.", **options)


def _upper_bound(p, radius):
    """Upper endpoint of {q: KL(Bern(p) || Bern(q)) <= radius}, rounded outward."""
    if p == 0:
        return -math.expm1(-radius)
    if p == 1:
        return 1.
    left, right = p, 1.
    for _ in range(60):
        q = (left + right) / 2
        if q in (left, right):
            break
        kl = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
        if kl <= radius:
            left = q
        else:
            right = q
    return right


def auc_sensitivity(method_auc, control_auc, smaller_class):
    """Simultaneous one-sided U-statistic bounds for two fixed scores on IID class samples."""
    if (isinstance(smaller_class, (bool, np.bool_)) or not isinstance(smaller_class, (int, np.integer))
            or smaller_class <= 0 or not 0 <= method_auc <= 1 or not 0 <= control_auc <= 1):
        raise ValueError("Expected two AUC values and a positive smaller class size")
    radius = math.log(4 / .05) / smaller_class
    def limits(p):
        return 1 - _upper_bound(1 - p, radius), _upper_bound(p, radius)
    mlo, mhi = limits(method_auc)
    clo, chi = limits(control_auc)
    return dict(method="two_sample_u_kl_bonferroni", level=.95, smaller_class=int(smaller_class),
                low=max(-1., mlo - chi), high=min(1., mhi - clo),
                sparse_errors=bool(smaller_class * min(method_auc, control_auc, 1-method_auc, 1-control_auc) < 1),
                assumption="Conservative. Independent IID rows within classes and fixed scores. No selection adjustment.")
