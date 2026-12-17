"""Tabular scoring functions from the original evaluator, without unrelated task loaders."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(name, y, pred):
    if name == "auc":
        return float(roc_auc_score(y, pred))
    if name == "rmse":
        return float(np.sqrt(mean_squared_error(y, pred)))
    raise ValueError(name)


class Tabular:
    def score(self, workspace, answer):
        sub = pd.read_csv(workspace / "submission.csv")
        if list(sub) != ["id", self.spec["target"]] or not sub.id.is_unique or set(sub.id) != set(self.reference.index):
            raise ValueError("Invalid columns, missing, extra or duplicate IDs")
        pred = sub.set_index("id").loc[self.reference.index].iloc[:, 0].to_numpy(dtype=float)
        if not np.isfinite(pred).all() or (self.name == "auc" and ((pred < 0) | (pred > 1)).any()):
            raise ValueError("Invalid predictions")
        extra = {"brier": float(brier_score_loss(self.reference, pred))} if self.name == "auc" else {
            "mae": float(mean_absolute_error(self.reference, pred))}
        return {self.name: metric(self.name, self.reference, pred), **extra,
                "rows": len(pred), "sha256": sha(workspace/"submission.csv")}
