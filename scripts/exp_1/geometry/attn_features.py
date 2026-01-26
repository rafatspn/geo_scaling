from __future__ import annotations

from typing import Dict

import numpy as np

def _entropy(p: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    return -np.sum(p * np.log(p), axis=axis)


def attention_feature_vector(attn: np.ndarray, topk: int = 32) -> Dict[str, float]:
    H, S, _ = attn.shape

    ent = _entropy(attn, axis=-1)
    ent_mean = float(np.mean(ent))

    maxw = float(np.mean(np.max(attn, axis=-1)))

    k = min(topk, S)
    part = np.partition(attn, kth=S - k, axis=-1)[:, :, -k:]
    topk_mass = float(np.mean(np.sum(part, axis=-1)))

    l1 = np.sum(attn, axis=-1) + 1e-12
    l2 = np.sqrt(np.sum(attn ** 2, axis=-1) + 1e-12)
    sparsity = float(np.mean(1.0 - (l2 / l1) / np.sqrt(S)))

    return {
        "attn_entropy_mean": ent_mean,
        "attn_max_weight_mean": maxw,
        "attn_topk_mass_mean": topk_mass,
        "attn_sparsity_proxy": sparsity,
    }
