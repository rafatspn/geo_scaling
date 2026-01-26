from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# Step 6C: Weight-space geometry features

def fro_norm(W: np.ndarray) -> float:
    return float(np.linalg.norm(W.astype(np.float64, copy=False), ord="fro"))


def spectral_norm_power_iter(W: np.ndarray, iters: int = 20, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    Wf = W.astype(np.float64, copy=False)
    m, n = Wf.shape
    v = rng.standard_normal(size=(n,))
    v = v / (np.linalg.norm(v) + 1e-12)
    for _ in range(iters):
        u = Wf @ v
        u = u / (np.linalg.norm(u) + 1e-12)
        v = Wf.T @ u
        v = v / (np.linalg.norm(v) + 1e-12)
    sv = np.linalg.norm(Wf @ v)
    return float(sv)


def effective_rank_from_sketch(W: np.ndarray, rank: int = 64, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    Wf = W.astype(np.float64, copy=False)
    in_dim = Wf.shape[1]
    r = min(rank, in_dim)
    R = rng.standard_normal(size=(in_dim, r))
    S = Wf @ R  # (out_dim, r)
    # small SVD
    s = np.linalg.svd(S, compute_uv=False)
    s2 = s ** 2
    tot = float(np.sum(s2))
    if tot <= 0:
        return 0.0
    p = s2 / tot
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
    return float(np.exp(ent))


def weight_feature_vector(mats: Dict[str, np.ndarray], seed_base: int = 0) -> Dict[str, float]:
    if not mats:
        return {"w_fro_mean": 0.0, "w_spec_mean": 0.0, "w_erank_mean": 0.0}

    fro = []
    spec = []
    er = []
    for i, (name, W) in enumerate(sorted(mats.items())):
        sd = seed_base + (i + 1) * 997
        fro.append(fro_norm(W))
        spec.append(spectral_norm_power_iter(W, seed=sd))
        er.append(effective_rank_from_sketch(W, seed=sd))

    return {
        "w_fro_mean": float(np.mean(fro)),
        "w_spec_mean": float(np.mean(spec)),
        "w_erank_mean": float(np.mean(er)),
        "w_erank_std": float(np.std(er)),
    }
