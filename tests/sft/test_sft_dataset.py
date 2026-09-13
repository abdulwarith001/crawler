"""
Unit tests for PyTorch SFTDataset and DataLoader batching.
"""

import os
import pytest
import torch
from torch.utils.data import DataLoader

from llm.sft.dataset import SFTDataset
from llm.tokenizer.tokenizer import Tokenizer


def test_sft_dataset_loading_and_batching():
    tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    if not os.path.exists(tokenizer_path):
        pytest.skip("Tokenizer not found")

    tokenizer = Tokenizer.load(tokenizer_path)
    fixture_path = "tests/fixtures/sft_tiny.jsonl"

    dataset = SFTDataset(
        json_or_jsonl_path=fixture_path,
        tokenizer=tokenizer,
        max_context_length=1024,
    )

    assert len(dataset) > 0

    sample = dataset[0]
    assert "input_ids" in sample
    assert "labels" in sample
    assert "attention_mask" in sample

    assert isinstance(sample["input_ids"], torch.Tensor)
    assert isinstance(sample["labels"], torch.Tensor)
    assert sample["input_ids"].dim() == 1
    assert sample["input_ids"].shape == sample["labels"].shape

    # Pad collation test for dataloader
    def sft_collate_fn(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        batch_inp = []
        batch_lbl = []
        batch_attn = []

        for item in batch:
            seq_len = item["input_ids"].shape[0]
            pad_len = max_len - seq_len

            inp = torch.cat([item["input_ids"], torch.full((pad_len,), 0, dtype=torch.long)])
            lbl = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
            attn = torch.cat([item["attention_mask"], torch.full((pad_len,), 0, dtype=torch.long)])

            batch_inp.append(inp)
            batch_lbl.append(lbl)
            batch_attn.append(attn)

        return {
            "input_ids": torch.stack(batch_inp),
            "labels": torch.stack(batch_lbl),
            "attention_mask": torch.stack(batch_attn),
        }

    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=sft_collate_fn)
    batch = next(iter(loader))

    assert batch["input_ids"].shape[0] == 4
    assert batch["labels"].shape[0] == 4
    assert batch["input_ids"].dim() == 2
    assert batch["labels"].dim() == 2
