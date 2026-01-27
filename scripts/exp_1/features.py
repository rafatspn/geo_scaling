from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from scripts.exp_1.geometry.attn_features import attention_feature_vector
from scripts.exp_1.geometry.rep_features import rep_feature_vector
from scripts.exp_1.geometry.weight_features import weight_feature_vector, weight_feature_vector_v2
from scripts.exp_1.model_utils import (
    LayerBuckets,
    choose_layer_buckets,
    extract_known_weight_matrices_from_block,
    get_block_modules,
    get_transformer_layer_count,
)
from scripts.exp_1.utils import ensure_dir, sha1_str


# Step 6: Geometry extraction protocol (3 layer buckets)


def features_cache_path(cache_dir: str, model_id: str, token_blocks_path: str, revision:str) -> str:
    key = f"features|{model_id}|{token_blocks_path}|{revision}"
    hid = sha1_str(key)[:16]
    return str(Path(cache_dir) / "features" / f"feat_{hid}.npz")


def _sample_token_vectors(hidden: torch.Tensor, max_tokens: int = 256) -> np.ndarray:
    b, s, d = hidden.shape
    X = hidden.reshape(b * s, d)
    n = X.shape[0]
    if n <= max_tokens:
        return X.detach().float().cpu().numpy()
    idx = np.linspace(0, n - 1, num=max_tokens, dtype=np.int64)
    return X[idx].detach().float().cpu().numpy()


@torch.no_grad()
def compute_object_features(
    model,
    token_blocks: np.ndarray,
    geom_batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_tokens_per_layer: int = 256,
    seed_base: int = 0,
) -> Dict[str, float]:
    model.eval()

    # Step 6: choose early/mid/late layers
    n_layers = get_transformer_layer_count(model)
    buckets = choose_layer_buckets(n_layers)

    print(f"Total number of layers: {n_layers}")
    print(buckets)

    blocks = get_block_modules(model)

    weight_feats = {}

    for bucket_name, layer_idxs in [("early", buckets.early), ("mid", buckets.mid), ("late", buckets.late)]:
        mats = {}
        for li in layer_idxs:
            mats_li = extract_known_weight_matrices_from_block(blocks[li])

            # NEW: standard name format "layer{li}.{kind}"
            for k, v in mats_li.items():
                mats[f"layer{li}.{k}"] = v

        # Mmore weight features
        wf = weight_feature_vector_v2(
            mats,
            seed_base=seed_base + 10_000,
            spec_iters=20,
            erank_rank=64,
            dist_sample=200_000,
        )

        # bucket prefixing
        for k, v in wf.items():
            weight_feats[f"{bucket_name}_{k}"] = float(v)


    print(weight_feats)
    rep_accum: Dict[str, List[float]] = {}
    attn_accum: Dict[str, List[float]] = {}

    n_batches = int(np.ceil(token_blocks.shape[0] / geom_batch_size))
    for bi in tqdm(range(n_batches), desc="geom_forward", leave=False):
        sl = slice(bi * geom_batch_size, min((bi + 1) * geom_batch_size, token_blocks.shape[0]))
        x = torch.from_numpy(np.array(token_blocks[sl], copy=False)).long().to(device, non_blocking=True)

        if hasattr(model.config, 'output_attentions'):
            print(f"output_attentions supported: {model.config.output_attentions}")

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model(
                    input_ids=x,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                )
        else:
            out = model(
                input_ids=x,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=False,
            )

        hidden_states = out.hidden_states
        attentions = out.attentions        

        # print("*****************Hidden States********************")
        # print(hidden_states)
        # print("*****************Attentions********************")
        # print(attentions)

        for bucket_name, layer_idxs in [("early", buckets.early), ("mid", buckets.mid), ("late", buckets.late)]:
            for li in layer_idxs:
                h = hidden_states[li + 1]  # (B, S, D)
                X = _sample_token_vectors(h, max_tokens=max_tokens_per_layer)
                rf = rep_feature_vector(X, seed=seed_base + li)

                for k, v in rf.items():
                    rep_accum.setdefault(f"{bucket_name}_{k}", []).append(float(v))

                # # attention layer li is attentions[li]
                # a = attentions[li]  # (B, H, S, S)
                # # average over batch first (deterministic)
                # a0 = a.mean(dim=0).detach().float().cpu().numpy()  # (H, S, S)
                # af = attention_feature_vector(a0)

                # for k, v in af.items():
                #     attn_accum.setdefault(f"{bucket_name}_{k}", []).append(float(v))

    rep_feats = {k: float(np.mean(v)) for k, v in rep_accum.items()}
    attn_feats = {k: float(np.mean(v)) for k, v in attn_accum.items()}

    flat = {}
    flat.update(rep_feats)
    flat.update(attn_feats)
    flat.update(weight_feats)
    return flat


def save_features_npz(path: str, features: Dict[str, float]) -> None:
    ensure_dir(Path(path).parent)
    np.savez_compressed(path, **{k: np.array(v, dtype=np.float32) for k, v in features.items()})


def load_features_npz(path: str) -> Dict[str, float]:
    data = np.load(path)
    return {k: float(data[k]) for k in data.files}
