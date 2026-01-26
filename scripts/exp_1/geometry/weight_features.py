from __future__ import annotations

from typing import Dict, Tuple, List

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

def weight_dist_stats(W: np.ndarray, *, seed: int = 0, sample: int = 200_000) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    Wf = W.astype(np.float64, copy=False).ravel()
    n = Wf.size
    if n == 0:
        return {"abs_mean": np.nan, "std": np.nan, "abs_p50": np.nan, "abs_p90": np.nan, "abs_p99": np.nan}

    if n > sample:
        idx = rng.integers(0, n, size=sample, endpoint=False)
        Ws = Wf[idx]
    else:
        Ws = Wf

    absWs = np.abs(Ws)
    return {
        "abs_mean": float(absWs.mean()),
        "std": float(Ws.std()),
        "abs_p50": float(np.quantile(absWs, 0.50)),
        "abs_p90": float(np.quantile(absWs, 0.90)),
        "abs_p99": float(np.quantile(absWs, 0.99)),
    }


def _kind_from_name(name: str) -> str:
    parts = name.split(".")
    return parts[-1] if parts else name


def _split_qkv_if_packed(kind: str, W: np.ndarray) -> Dict[str, np.ndarray]:
   
    # If kind is 'attn_qkv' and out_dim divisible by 3, split into q/k/v.

    if kind != "attn_qkv":
        return {kind: W}
    out_dim = W.shape[0]
    if out_dim % 3 != 0:
        return {kind: W}
    h = out_dim // 3
    return {
        "attn_q": W[:h, :],
        "attn_k": W[h:2*h, :],
        "attn_v": W[2*h:3*h, :],
    }


def weight_feature_vector_v2(
    mats: Dict[str, np.ndarray],
    *,
    seed_base: int = 0,
    spec_iters: int = 20,
    erank_rank: int = 64,
    dist_sample: int = 200_000,
) -> Dict[str, float]:
    if not mats:
        return {"w_exists": 0.0}

    buckets: Dict[str, List[float]] = {}
    feats: Dict[str, float] = {"w_exists": 1.0}

    for i, (name, Wraw) in enumerate(sorted(mats.items())):
        base_kind = _kind_from_name(name)
        sd = seed_base + (i + 1) * 997

        sub = _split_qkv_if_packed(base_kind, Wraw)
        for kind, W in sub.items():
            sdi = sd + (hash(kind) & 0xFFFF)

            fn = fro_norm(W)
            sn = spectral_norm_power_iter(W, iters=spec_iters, seed=sdi)
            er = effective_rank_from_sketch(W, rank=erank_rank, seed=sdi)
            ds = weight_dist_stats(W, seed=sdi, sample=dist_sample)

            buckets.setdefault(f"{kind}_fro", []).append(fn)
            buckets.setdefault(f"{kind}_spec", []).append(sn)
            buckets.setdefault(f"{kind}_erank", []).append(er)
            for k, v in ds.items():
                buckets.setdefault(f"{kind}_dist_{k}", []).append(float(v))

    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        feats[f"w_{k}_mean"] = float(arr.mean())
        feats[f"w_{k}_std"] = float(arr.std())

    return feats