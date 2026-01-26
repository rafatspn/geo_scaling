from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    lo: float
    hi: float


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> BootstrapCI:
    rng = np.random.default_rng(seed)
    n = values.size
    if n == 0:
        return BootstrapCI(mean=0.0, lo=0.0, hi=0.0)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(float(np.mean(values[idx])))
    boots = np.array(boots, dtype=np.float64)
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return BootstrapCI(mean=float(np.mean(values)), lo=lo, hi=hi)
