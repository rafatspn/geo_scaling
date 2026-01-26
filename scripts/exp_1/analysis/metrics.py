from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Step 13: metrics (MAE/MSE + rank correlation)

def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (np.linalg.norm(rx) * np.linalg.norm(ry)) + 1e-12
    return float((rx @ ry) / denom)


def rank_corr_at_fixed_step(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    steps = df["step_int"].astype(int).values
    uniq = np.unique(steps)
    vals = []
    for st in uniq:
        idx = np.where(steps == st)[0]
        if idx.size < 3:
            continue
        vals.append(spearmanr(y_true[idx], y_pred[idx]))
    if not vals:
        return 0.0
    return float(np.mean(vals))
