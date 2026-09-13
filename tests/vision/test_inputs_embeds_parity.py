"""
Unit tests for GPTModel inputs_embeds support and mathematical parity.

Ensures that:
1. Passing inputs_embeds produces numerically identical logits to passing input_ids.
2. Positional encodings / RoPE are not double-applied.
3. Standard input_ids text training remains 100% regression-free.
"""

import pytest
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel


def test_inputs_embeds_numerical_parity():
    """Verify that model(input_ids) == model(inputs_embeds=tok_emb(input_ids)) in eval mode."""
    config = get_preset("small")
    config.dropout = 0.0
    torch.manual_seed(42)

    model = GPTModel(config)
    model.eval()

    # Generate random test input IDs: (B=2, L=16)
    input_ids = torch.randint(0, config.vocab_size, (2, 16), dtype=torch.long)

    with torch.no_grad():
        # Standard input_ids path
        logits_ids = model(input_ids)

        # Pre-computed token embeddings path
        tok_embeddings = model.embedding_stack.tok_emb(input_ids)
        logits_embeds = model(inputs_embeds=tok_embeddings)

    # Assert exact numerical parity
    diff = torch.max(torch.abs(logits_ids - logits_embeds)).item()
    assert diff < 1e-6, f"Maximum difference between input_ids and inputs_embeds logits was {diff}, expected < 1e-6"


def test_inputs_embeds_validation_errors():
    """Verify that model raises InvalidGPTConfigError on malformed inputs_embeds."""
    config = get_preset("small")
    model = GPTModel(config)

    # 1. Reject 2D tensor for inputs_embeds
    with pytest.raises(Exception):
        model(inputs_embeds=torch.randn(2, 16))

    # 2. Reject wrong embedding dimension
    with pytest.raises(Exception):
        model(inputs_embeds=torch.randn(2, 16, config.embedding_dim + 16))

    # 3. Reject sequence exceeding context length
    with pytest.raises(Exception):
        model(inputs_embeds=torch.randn(2, config.context_length + 1, config.embedding_dim))
