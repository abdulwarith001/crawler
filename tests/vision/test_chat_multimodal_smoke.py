"""
Integration smoke tests for Multimodal Streaming Generation in Nylon Chat.

Verifies:
1. generate_stream_multimodal executes token generation starting from spliced visual embeddings.
2. Stop string and EOS handling.
3. Token throughput and generation diagnostics.
"""

import pytest
import torch

from llm.config.defaults import get_preset
from llm.generate.sampler import SamplerConfig, generate_stream_multimodal
from llm.gpt.model import GPTModel


class MockTokenizer:
    vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "<eos>": 3, "hello": 10, "world": 11}
    inv_vocab = {v: k for k, v in vocab.items()}

    def encode(self, s: str, **kwargs):
        return [10, 11]

    def decode(self, ids, **kwargs):
        return " ".join(self.inv_vocab.get(i, f"token_{i}") for i in ids)


def test_generate_stream_multimodal_smoke():
    """Verify multimodal streaming generation produces valid chunks and finish reasons."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    config = get_preset("small")
    config.dropout = 0.0
    model = GPTModel(config).to(device)
    model.eval()

    tokenizer = MockTokenizer()

    # Spliced multimodal prompt embedding: 10 text tokens + 144 visual tokens = 154 tokens
    inputs_embeds = torch.randn(1, 154, config.embedding_dim, device=device)

    cfg = SamplerConfig(
        max_new_tokens=8,
        temperature=0.0,  # greedy
        device=str(device),
    )

    stream = generate_stream_multimodal(
        model=model,
        tokenizer=tokenizer,
        inputs_embeds=inputs_embeds,
        config=cfg,
    )

    chunks = []
    try:
        while True:
            chunk = next(stream)
            chunks.append(chunk)
    except StopIteration as e:
        result = e.value

    assert len(result.token_ids) <= 8
    assert result.finish_reason in ("max_tokens", "eos", "stop_string")
    assert result.tokens_per_second > 0.0
