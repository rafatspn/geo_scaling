from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
from datasets import load_dataset 

from scripts.exp_1.utils import ensure_dir, jsonl_read, jsonl_write, sha1_str


# Step 3 + Step 6


def manifest_id(hf_dataset: str, hf_subset:str, hf_split: str, hf_text_field: str, num_text_docs: int, shuffle_docs: bool, data_seed: int) -> str:
    key = f"{hf_dataset}|{hf_subset}|{hf_split}|{hf_text_field}|{num_text_docs}|shuffle={shuffle_docs}|seed={data_seed}"
    return sha1_str(key)[:16]


def build_text_manifest(
    cache_dir: str,
    hf_dataset: str,
    hf_subset: str,
    hf_split: str,
    hf_text_field: str,
    num_text_docs: int,
    shuffle_docs: bool = False,
    data_seed: int = 123,
) -> str:
    mid = manifest_id(hf_dataset, hf_subset, hf_split, hf_text_field, num_text_docs, shuffle_docs, data_seed)
    out_path = str(Path(cache_dir) / "manifests" / f"c4_{mid}.jsonl")
    if Path(out_path).exists():
        return out_path

    ensure_dir(Path(out_path).parent)

    ds = load_dataset(hf_dataset, hf_subset, split=hf_split, streaming=True)
    if shuffle_docs:
        ds = ds.shuffle(seed=data_seed)

    records = []
    for i, ex in enumerate(ds):
        if i >= num_text_docs:
            break
        text = ex.get(hf_text_field) if isinstance(ex, dict) else getattr(ex, hf_text_field, None)
        if text is None:
            raise KeyError(f"text field '{hf_text_field}' not found in dataset example keys={list(ex.keys())}")
        records.append({"doc_i": i, "text": str(text)})

    jsonl_write(records, out_path)
    return out_path

def token_blocks_cache_path(cache_dir: str, model_id: str, manifest_path: str, seq_len: int, num_blocks: int) -> str:
    key = f"{model_id}|{manifest_path}|seq={seq_len}|blocks={num_blocks}"
    hid = sha1_str(key)[:16]
    return str(Path(cache_dir) / "token_blocks" / f"tok_{hid}.npy")


def pack_token_blocks_from_manifest(
    cache_dir: str,
    model_id: str,
    manifest_path: str,
    seq_len: int,
    num_blocks: int,
    tokenizer,
) -> str:
    out_path = token_blocks_cache_path(cache_dir, model_id, manifest_path, seq_len, num_blocks)
    if Path(out_path).exists():
        return out_path

    ensure_dir(Path(out_path).parent)

    token_buffer: List[int] = []
    blocks: List[np.ndarray] = []

    eos_id = getattr(tokenizer, "eos_token_id", None)

    for rec in jsonl_read(manifest_path):
        text = rec["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if eos_id is not None:
            ids = ids + [int(eos_id)]
        token_buffer.extend([int(x) for x in ids])

        while len(token_buffer) >= seq_len and len(blocks) < num_blocks:
            blk = np.array(token_buffer[:seq_len], dtype=np.int32)
            blocks.append(blk)
            token_buffer = token_buffer[seq_len:]

        if len(blocks) >= num_blocks:
            break

    if len(blocks) < num_blocks:
        raise RuntimeError(
            f"Insufficient tokens to build {num_blocks} blocks of length {seq_len}. "
            f"Built only {len(blocks)}. Increase num_text_docs or reduce num_blocks."
        )

    arr = np.stack(blocks, axis=0)
    np.save(out_path, arr)
    return out_path


def load_token_blocks(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")
