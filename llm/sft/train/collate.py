"""
SFT Dynamic Padding & Collation Utilities.
"""

from typing import Dict, List
import torch


def sft_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Dynamically pads input_ids, labels, and attention masks to the maximum sequence length in the batch.
    Supports both 1D token attention masks and 3D document-isolated attention masks (1, L, L).
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)
    batch_inp = []
    batch_lbl = []
    batch_attn = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        inp = torch.cat([item["input_ids"], torch.full((pad_len,), 0, dtype=torch.long)]) if pad_len > 0 else item["input_ids"]
        lbl = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]) if pad_len > 0 else item["labels"]

        attn = item["attention_mask"]
        if attn.dim() == 1:
            if pad_len > 0:
                attn = torch.cat([attn, torch.full((pad_len,), 0, dtype=attn.dtype)])
        elif attn.dim() == 3:
            if pad_len > 0:
                new_attn = torch.zeros((1, max_len, max_len), dtype=attn.dtype, device=attn.device)
                new_attn[:, :seq_len, :seq_len] = attn
                attn = new_attn

        batch_inp.append(inp)
        batch_lbl.append(lbl)
        batch_attn.append(attn)

    return {
        "input_ids": torch.stack(batch_inp),
        "labels": torch.stack(batch_lbl),
        "attention_mask": torch.stack(batch_attn),
    }
