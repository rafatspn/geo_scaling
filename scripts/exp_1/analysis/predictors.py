from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Step 7: fairness control (PCA to fixed dim)
# Step 11: same model capacity (ridge) for each object type


OBJECT_PREFIXES = {
    "rep": ("early_rep_", "mid_rep_", "late_rep_"),
    "attn": ("early_attn_", "mid_attn_", "late_attn_"),
    "w": ("early_w_", "mid_w_", "late_w_"),
}


def select_feature_columns(df: pd.DataFrame, object_type: str) -> List[str]:
    prefixes = OBJECT_PREFIXES[object_type]
    cols = []
    for c in df.columns:
        if any(c.startswith(p) for p in prefixes):
            cols.append(c)
    cols.sort()
    print("Prining selected feature columns:")
    print(prefixes)
    return cols


@dataclass
class RidgeModel:
    pipeline: Pipeline
    feature_cols: List[str]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].astype(float).values
        return self.pipeline.predict(X)


def fit_ridge_with_pca(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    object_type: str,
    pca_dim: int,
    ridge_alphas: List[float],
) -> RidgeModel:
    cols = select_feature_columns(df_train, object_type)
    X = df_train[cols].astype(float).values
    
    best = None
    best_alpha = None
    best_mse = None

    for a in ridge_alphas:
        pipe = Pipeline(
            steps=[
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("pca", PCA(n_components=min(pca_dim, X.shape[1]), random_state=0)),
                ("ridge", Ridge(alpha=a, random_state=0)),
            ]
        )
        print("Printing y_train:")
        print(y_train)
        pipe.fit(X, y_train)
        pred = pipe.predict(X)
        mse = float(np.mean((pred - y_train) ** 2))
        if best_mse is None or mse < best_mse:
            best_mse = mse
            best = pipe
            best_alpha = a

    assert best is not None
    return RidgeModel(pipeline=best, feature_cols=cols)
