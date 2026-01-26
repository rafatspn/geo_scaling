from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Step 2: primary target is validation cross-entropy (NLL)

class TokenBlocksDataset(Dataset):
    def __init__(self, blocks: np.ndarray):
        self.blocks = blocks

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = torch.from_numpy(np.array(self.blocks[idx], copy=False)).long()
        return {"input_ids": x}


@dataclass(frozen=True)
class LossResult:
    nll: float         
    tokens: int  
    batches: int


@torch.no_grad()
def eval_nll_on_blocks(
    model,
    blocks: np.ndarray,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> LossResult:
    ds = TokenBlocksDataset(blocks)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    n_batches = 0

    for batch in tqdm(dl, desc="eval_loss", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = input_ids.clone()

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss
        else:
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss

        bsz, seqlen = input_ids.shape
        total_loss_sum += float(loss.item()) * int(bsz * seqlen)
        total_tokens += int(bsz * seqlen)
        n_batches += 1

    nll = total_loss_sum / max(1, total_tokens)
    return LossResult(nll=nll, tokens=total_tokens, batches=n_batches)
