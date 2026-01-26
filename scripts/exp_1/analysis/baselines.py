from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def build_scaling_features(df: pd.DataFrame) -> np.ndarray:
    logN = np.log(np.clip(df["params"].astype(float).values, 1.0, None))
    logS = np.log(np.clip(df["step_int"].astype(float).values + 1.0, 1.0, None))
    X = np.stack([logN, logS], axis=1)
    return X


@dataclass
class ScalingBaseline:
    model: LinearRegression

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = build_scaling_features(df)
        return self.model.predict(X)


def fit_scaling_baseline(df_train: pd.DataFrame, y_train: np.ndarray) -> ScalingBaseline:
    X = build_scaling_features(df_train)
    lr = LinearRegression()
    lr.fit(X, y_train)
    return ScalingBaseline(model=lr)

def build_early_loss_features(df: pd.DataFrame) -> np.ndarray:
    el = df["early_nll"].astype(float).values
    logS = np.log(np.clip(df["step_int"].astype(float).values + 1.0, 1.0, None))
    return np.stack([el, logS], axis=1)
