from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Step 10: leakage-safe splits (grouped by size / time blocks)

@dataclass(frozen=True)
class Split:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def make_size_holdout_split(df: pd.DataFrame, size_holdout: List[str]) -> Split:
    is_control = df["family"].astype(str).values == "controlled"
    is_holdout = df["size"].astype(str).isin(size_holdout).values
    test = np.where(is_control & is_holdout)[0]
    train = np.where(~(is_control & is_holdout))[0]
    return Split(name=f"size_holdout_{'-'.join(size_holdout)}", train_idx=train, test_idx=test)


# def make_time_holdout_split(df: pd.DataFrame, frac: float) -> Split:
#     """
#     Hold out early time blocks per run (here: per size in controlled family).
#     Expects columns:
#       - family
#       - size
#       - step (int)
#     """
#     is_control = df["family"].astype(str).values == "controlled"
#     test_mask = np.zeros(len(df), dtype=bool)

#     for size, g in df[is_control].groupby("size"):
#         steps = g["step_int"].astype(int).values
#         # early block = lowest frac of steps within that size
#         thr = np.quantile(steps, frac)
#         early_idx = g.index[steps <= thr].values
#         test_mask[early_idx] = True

#     test = np.where(test_mask)[0]
#     train = np.where(~test_mask)[0]
#     return Split(name=f"time_holdout_early_frac{frac}", train_idx=train, test_idx=test)

def make_time_holdout_split(df: pd.DataFrame, frac: float) -> Split:
    is_control = df["family"].astype(str).values == "controlled"
    test_mask = np.zeros(len(df), dtype=bool)

    for size, g in df[is_control].groupby("size"):
        steps = g["step_int"].astype(int).values

        # late block = highest frac of steps within that size
        thr = np.quantile(steps, 1.0 - frac)
        late_idx = g.index[steps >= thr].values
        test_mask[late_idx] = True

    # IMPORTANT: restrict train/test to controlled rows only
    test = np.where(test_mask & is_control)[0]
    train = np.where((~test_mask) & is_control)[0]

    return Split(name=f"time_holdout_late_frac{frac}", train_idx=train, test_idx=test)

def make_ood_stress_split(df: pd.DataFrame) -> Split:
    is_ood = df["family"].astype(str).values == "ood"
    test = np.where(is_ood)[0]
    train = np.where(~is_ood)[0]
    return Split(name="ood_stress", train_idx=train, test_idx=test)
