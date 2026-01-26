from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def _center_rows(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def _gram_eigs(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Compute eigenvalues of covariance via Gram matrix:
      G = X X^T / n
    If X is (n, d) with n << d, this is cheaper than dxd covariance.

    Returns eigenvalues (non-negative), length n.
    """
    n = X.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    Xc = _center_rows(X).astype(np.float64, copy=False)
    G = (Xc @ Xc.T) / max(1, n)
    G = 0.5 * (G + G.T)
    w = np.linalg.eigvalsh(G)
    w = np.clip(w, 0.0, None)
    return w + eps


def participation_ratio(eigs: np.ndarray) -> float:
    s1 = float(np.sum(eigs))
    s2 = float(np.sum(eigs ** 2))
    if s2 <= 0:
        return 0.0
    return (s1 * s1) / s2


def effective_rank(eigs: np.ndarray) -> float:
    s = float(np.sum(eigs))
    if s <= 0:
        return 0.0
    p = eigs / s
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
    return float(np.exp(ent))


def anisotropy_top1_ratio(eigs: np.ndarray) -> float:
    s = float(np.sum(eigs))
    if s <= 0:
        return 0.0
    return float(np.max(eigs) / s)


def mean_vector_norm(X: np.ndarray) -> float:
    if X.size == 0:
        return 0.0
    nrm = np.linalg.norm(X.astype(np.float64, copy=False), axis=1)
    return float(np.mean(nrm))


def mean_pairwise_cosine(X: np.ndarray, max_pairs: int = 20000, seed: int = 0) -> float:
    n = X.shape[0]
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    Xn = X.astype(np.float64, copy=False)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)

    m = min(max_pairs, n * (n - 1) // 2)
    if m <= 0:
        return 0.0

    i = rng.integers(0, n, size=m)
    j = rng.integers(0, n, size=m)
    mask = i != j
    i, j = i[mask], j[mask]
    if i.size == 0:
        return 0.0
    cos = np.sum(Xn[i] * Xn[j], axis=1)
    return float(np.mean(cos))


def two_nn_intrinsic_dim(X: np.ndarray) -> float:
    n = X.shape[0]
    if n < 10:
        return 0.0

    Xf = X.astype(np.float64, copy=False)
    Xf = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-12)

    D = np.sum((Xf[:, None, :] - Xf[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(D, np.inf)
    nn1 = np.min(D, axis=1)

    idx1 = np.argmin(D, axis=1)
    D2 = D.copy()
    D2[np.arange(n), idx1] = np.inf
    nn2 = np.min(D2, axis=1)

    r = np.sqrt(nn2 / (nn1 + 1e-12))
    r = np.clip(r, 1e-6, None)
    y = np.sort(np.log(r))
    x = np.log(np.arange(1, n + 1) / n)

    A = np.vstack([x, np.ones_like(x)]).T
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    if slope <= 1e-12:
        return 0.0
    return float(1.0 / slope)


def rep_feature_vector(X: np.ndarray, seed: int = 0) -> Dict[str, float]:
    eigs = _gram_eigs(X)
    feats = {
        "rep_participation_ratio": participation_ratio(eigs),
        "rep_effective_rank": effective_rank(eigs),
        "rep_anisotropy_top1_ratio": anisotropy_top1_ratio(eigs),
        "rep_mean_norm": mean_vector_norm(X),
        "rep_mean_pairwise_cosine": mean_pairwise_cosine(X, seed=seed),
        "rep_twoNN_dim": two_nn_intrinsic_dim(X),
    }
    return feats
