from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from scripts.exp_1.utils import safe_int


# Step 1: model ids
def build_pythia_model_ids(sizes: List[str], steps: List[int], deduped: bool) -> List[str]:
    #Step - 1 Pythia
    out = []
    for s in sizes:
        base = f"EleutherAI/pythia-{s}" + ("-deduped" if deduped else "")
        for st in steps:
            if st == 0:
                out.append(base)
            else:
                out.append(f"{base}-step{st}")
    return out


def parse_pythia_size(model_id: str) -> Optional[str]:
    # Extract "70m", "1b", etc from EleutherAI/pythia-70m-...
    try:
        name = model_id.split("/")[-1]
        parts = name.split("-")
        if len(parts) >= 2:
            return parts[1]
        return None
    except Exception:
        return None


def parse_step(model_id: str) -> int:
    # If step string contains "-stepXXXXX", parse it, else 0.
    name = model_id.split("/")[-1]
    if "-step" in name:
        tail = name.split("-step")[-1]
        return safe_int(tail, default=0) or 0
    return 0

# Step 4: skip models that can't handle 2048

def model_supports_seq_len(model_config, seq_len: int) -> bool:
    #require max_position_embeddings >= seq_len
    mpe = getattr(model_config, "max_position_embeddings", None)
    if mpe is None:
        # Some configs hide this and in that case don't block
        return True
    try:
        return int(mpe) >= int(seq_len)
    except Exception:
        return True

# Step 6: 3 layer buckets (early/mid/late)


@dataclass(frozen=True)
class LayerBuckets:
    early: List[int]
    mid: List[int]
    late: List[int]


def get_transformer_layer_count(model) -> int:
    # Handle different tranformer model structures
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return len(model.gpt_neox.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return len(model.model.layers)
    # Fallback: try generic "layers"
    if hasattr(model, "layers"):
        return len(model.layers)
    raise AttributeError("Could not find transformer layers in model. Add a case in get_transformer_layer_count().")


def choose_layer_buckets(n_layers: int) -> LayerBuckets:
    
    # Step-6 Layers

    if n_layers < 3:
        idxs = list(range(n_layers))
        # pad by repetition
        while len(idxs) < 3:
            idxs.append(idxs[-1])
        return LayerBuckets(early=[idxs[0]], mid=[idxs[1]], late=[idxs[2]])

    early = [max(0, int(round(0.15 * (n_layers - 1))))]
    mid = [max(0, int(round(0.50 * (n_layers - 1))))]
    late = [max(0, int(round(0.85 * (n_layers - 1))))]
    return LayerBuckets(early=early, mid=mid, late=late)


# Weight extraction - 6C


def get_block_modules(model) -> List:
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "layers"):
        return list(model.layers)
    raise AttributeError("Could not find block modules for weight extraction.")


def _to_np(W: torch.Tensor) -> np.ndarray:
    return W.detach().to("cpu").float().numpy()


def extract_known_weight_matrices_from_block(block) -> Dict[str, np.ndarray]:
    mats: Dict[str, np.ndarray] = {}

    # Attention
    if hasattr(block, "attention"):
        attn = getattr(block, "attention", None)
        if attn is not None:
            qkv = getattr(attn, "query_key_value", None)
            if qkv is not None and hasattr(qkv, "weight"):
                mats["attn_qkv"] = _to_np(qkv.weight)

            dense = getattr(attn, "dense", None)
            if dense is not None and hasattr(dense, "weight"):
                mats["attn_o"] = _to_np(dense.weight)

        # MLP
        mlp = getattr(block, "mlp", None)
        if mlp is not None:
            w1 = getattr(mlp, "dense_h_to_4h", None)
            if w1 is not None and hasattr(w1, "weight"):
                mats["mlp_w1"] = _to_np(w1.weight)

            w2 = getattr(mlp, "dense_4h_to_h", None)
            if w2 is not None and hasattr(w2, "weight"):
                mats["mlp_w2"] = _to_np(w2.weight)

    if hasattr(block, "self_attn"):
        attn = getattr(block, "self_attn", None) or getattr(block, "attention", None)
        if attn is not None:
            q = getattr(attn, "q_proj", None)
            k = getattr(attn, "k_proj", None)
            v = getattr(attn, "v_proj", None)
            o = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None)

            has_qkv = (
                q is not None and k is not None and v is not None
                and hasattr(q, "weight") and hasattr(k, "weight") and hasattr(v, "weight")
            )

            if has_qkv:
                # Works even for GQA (k/v can have smaller out_features than q).
                mats["attn_qkv"] = _to_np(torch.cat([q.weight, k.weight, v.weight], dim=0))
            else:
                if q is not None and hasattr(q, "weight"):
                    mats["attn_q"] = _to_np(q.weight)
                if k is not None and hasattr(k, "weight"):
                    mats["attn_k"] = _to_np(k.weight)
                if v is not None and hasattr(v, "weight"):
                    mats["attn_v"] = _to_np(v.weight)

            if o is not None and hasattr(o, "weight"):
                mats["attn_o"] = _to_np(o.weight)

        # -------------------------
        # MLP (LLaMA SwiGLU: gate/up/down)
        # -------------------------
        mlp = getattr(block, "mlp", None) or getattr(block, "feed_forward", None)
        if mlp is not None:
            gate = getattr(mlp, "gate_proj", None) or getattr(mlp, "w1", None)
            up   = getattr(mlp, "up_proj", None)   or getattr(mlp, "w3", None)
            down = getattr(mlp, "down_proj", None) or getattr(mlp, "w2", None)

            has_gate_up = (
                gate is not None and up is not None
                and hasattr(gate, "weight") and hasattr(up, "weight")
            )

            if has_gate_up:
                # "w1" analog for SwiGLU = gate + up projections
                mats["mlp_w1"] = _to_np(torch.cat([gate.weight, up.weight], dim=0))
            else:
                if gate is not None and hasattr(gate, "weight"):
                    mats["mlp_gate"] = _to_np(gate.weight)
                if up is not None and hasattr(up, "weight"):
                    mats["mlp_up"] = _to_np(up.weight)

            if down is not None and hasattr(down, "weight"):
                mats["mlp_w2"] = _to_np(down.weight)

    return mats
