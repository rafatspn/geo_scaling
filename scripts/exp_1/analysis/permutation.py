from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

def permute_features(df: pd.DataFrame, feature_cols: List[str], seed: int = 0) -> pd.DataFrame:
    """
    Permute feature columns independently across rows.
    If signal is real, performance should collapse.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    for c in feature_cols:
        out[c] = rng.permutation(out[c].values)
    return out
