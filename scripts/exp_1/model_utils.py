from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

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


def extract_known_weight_matrices_from_block(block) -> Dict[str, np.ndarray]:
    mats: Dict[str, np.ndarray] = {}

    # GPTNeoX / Pythia
    if hasattr(block, "attention"):
        attn = block.attention
        if hasattr(attn, "query_key_value") and hasattr(attn.query_key_value, "weight"):
            mats["attn_qkv"] = attn.query_key_value.weight.detach().float().cpu().numpy()
        if hasattr(attn, "dense") and hasattr(attn.dense, "weight"):
            mats["attn_o"] = attn.dense.weight.detach().float().cpu().numpy()
    if hasattr(block, "mlp"):
        mlp = block.mlp
        if hasattr(mlp, "dense_h_to_4h") and hasattr(mlp.dense_h_to_4h, "weight"):
            mats["mlp_up"] = mlp.dense_h_to_4h.weight.detach().float().cpu().numpy()
        if hasattr(mlp, "dense_4h_to_h") and hasattr(mlp.dense_4h_to_h, "weight"):
            mats["mlp_down"] = mlp.dense_4h_to_h.weight.detach().float().cpu().numpy()

    # LLaMA
    if hasattr(block, "self_attn"):
        sa = block.self_attn
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            if hasattr(sa, name) and hasattr(getattr(sa, name), "weight"):
                mats[f"attn_{name}"] = getattr(sa, name).weight.detach().float().cpu().numpy()
    if hasattr(block, "mlp"):
        mlp = block.mlp
        for name in ["gate_proj", "up_proj", "down_proj"]:
            if hasattr(mlp, name) and hasattr(getattr(mlp, name), "weight"):
                mats[f"mlp_{name}"] = getattr(mlp, name).weight.detach().float().cpu().numpy()

    return mats
