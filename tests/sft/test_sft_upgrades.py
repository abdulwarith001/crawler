"""
Unit tests for SFT Enhancements: NEFTune and Document-Isolated Sequence Packing.
"""

import pytest
import torch
from torch.utils.data import Dataset as TorchDataset

from llm.config.model_config import ModelConfig
from llm.gpt.embedding_stack import EmbeddingStack
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.sft.train.collate import sft_collate_fn
from llm.sft.train.packing import PackedSFTDataset, build_document_causal_mask


class MockSFTDataset(TorchDataset):
    """Mock dataset producing synthetic variable-length conversation samples."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def test_neftune_train_vs_eval():
    """Verify that NEFTune injects noise in train mode but produces exact zero noise in eval mode."""
    config = ModelConfig(
        vocab_size=100,
        context_length=64,
        embedding_dim=32,
        num_layers=1,
        num_heads=2,
        mlp_hidden_dim=64,
        dropout=0.0,
        neftune_alpha=5.0,
    )
    stack = EmbeddingStack(config)
    input_ids = torch.randint(0, 100, (2, 16))

    # In eval mode: NEFTune must NOT be applied (exact equivalence with raw embeddings + pos)
    stack.eval()
    with torch.no_grad():
        eval_out_1 = stack(input_ids)
        eval_out_2 = stack(input_ids)
    assert torch.equal(eval_out_1, eval_out_2), "Eval mode must be strictly deterministic!"

    # In train mode: NEFTune must inject noise
    stack.train()
    train_out_1 = stack(input_ids)
    train_out_2 = stack(input_ids)
    assert not torch.equal(train_out_1, train_out_2), "Train mode with neftune_alpha > 0 must inject random noise!"

    # In train mode with neftune_alpha == 0: no noise
    config_no_noise = ModelConfig(
        vocab_size=100,
        context_length=64,
        embedding_dim=32,
        num_layers=1,
        num_heads=2,
        mlp_hidden_dim=64,
        dropout=0.0,
        neftune_alpha=0.0,
    )
    stack_no_noise = EmbeddingStack(config_no_noise)
    stack_no_noise.train()
    out_a = stack_no_noise(input_ids)
    out_b = stack_no_noise(input_ids)
    assert torch.equal(out_a, out_b), "Train mode with neftune_alpha == 0 must not inject noise (dropout=0)!"


def test_document_causal_mask_isolation():
    """Verify that doc isolation mask permits intra-doc causal attention and forbids cross-doc attention."""
    # doc_ids: Doc 0 has 3 tokens, Doc 1 has 2 tokens, 1 pad token (-1)
    # [0, 0, 0, 1, 1, -1]
    doc_ids = torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.long)
    mask = build_document_causal_mask(doc_ids)  # (1, 1, 6, 6)

    m = mask[0, 0]  # (6, 6)

    # Within Doc 0:
    assert m[0, 0].item() is True
    assert m[0, 1].item() is False  # Future token blocked
    assert m[1, 0].item() is True   # Past token allowed
    assert m[1, 1].item() is True
    assert m[2, 0].item() is True
    assert m[2, 1].item() is True
    assert m[2, 2].item() is True

    # Cross-document isolation: Doc 1 tokens looking at Doc 0 tokens
    assert m[3, 0].item() is False, "Doc 1 token cannot attend to Doc 0 token 0!"
    assert m[3, 1].item() is False, "Doc 1 token cannot attend to Doc 0 token 1!"
    assert m[3, 2].item() is False, "Doc 1 token cannot attend to Doc 0 token 2!"

    # Within Doc 1:
    assert m[3, 3].item() is True
    assert m[3, 4].item() is False  # Future token in doc 1 blocked
    assert m[4, 3].item() is True   # Past token in doc 1 allowed
    assert m[4, 4].item() is True

    # Padding token (-1):
    assert m[5, 5].item() is False, "Pad token cannot attend to itself!"
    assert m[4, 5].item() is False, "Active token cannot attend to pad token!"
    assert m[5, 4].item() is False, "Pad token cannot attend to active token!"


def test_packed_dataset_and_forward_pass():
    """Verify PackedSFTDataset end-to-end packing, collation, and forward pass through GPTModel."""
    # Create 4 synthetic conversations of lengths: 10, 15, 20, 25
    lengths = [10, 15, 20, 25]
    mock_samples = []
    for length in lengths:
        mock_samples.append({
            "input_ids": torch.randint(10, 50, (length,)),
            "labels": torch.full((length,), 1),
            "attention_mask": torch.ones(length, dtype=torch.long),
        })

    mock_base = MockSFTDataset(mock_samples)
    max_seq_len = 32

    # Pack into windows of size 32
    # 10 + 15 = 25 <= 32 (Pack 1: length 25 + 7 pad)
    # 20 <= 32 (Pack 2: length 20 + 12 pad)
    # 25 <= 32 (Pack 3: length 25 + 7 pad)
    packed_ds = PackedSFTDataset(mock_base, max_seq_len=max_seq_len, pad_token_id=0, ignore_index=-100)
    assert len(packed_ds) == 3, f"Expected 3 packed sequences, got {len(packed_ds)}"

    item0 = packed_ds[0]
    assert item0["input_ids"].shape == (max_seq_len,)
    assert item0["labels"].shape == (max_seq_len,)
    assert item0["attention_mask"].shape == (1, max_seq_len, max_seq_len)

    # Collate batch of 2 packed items
    batch = sft_collate_fn([packed_ds[0], packed_ds[1]])
    assert batch["input_ids"].shape == (2, max_seq_len)
    assert batch["labels"].shape == (2, max_seq_len)
    assert batch["attention_mask"].shape == (2, 1, max_seq_len, max_seq_len)

    # Run forward pass through GPTModel
    config = ModelConfig(
        vocab_size=100,
        context_length=max_seq_len,
        embedding_dim=32,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=64,
        dropout=0.0,
        neftune_alpha=5.0,
    )
    model = GPTModel(config)
    loss_fn = GPTCrossEntropyLoss(config=config, ignore_index=-100, shift_labels=True)

    # Forward in train mode
    model.train()
    logits = model(batch["input_ids"], mask=batch["attention_mask"])
    assert logits.shape == (2, max_seq_len, 100)

    loss = loss_fn(logits, batch["labels"])
    assert torch.isfinite(loss), f"Loss should be finite, got {loss.item()}"
    assert loss.item() > 0.0

    # Backward pass verification
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient for {name} should not be None"
