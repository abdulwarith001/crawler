"""
Unit tests for QKVProjection, HeadSplitter, HeadMerger, CausalMask, ScaledDotProductAttention, and CausalSelfAttention.
"""

import os
import tempfile
import pytest
import torch

from llm.attention.causal_mask import CausalMask
from llm.attention.config import AttentionConfig
from llm.attention.exceptions import InvalidAttentionError
from llm.attention.head_merger import HeadMerger
from llm.attention.head_splitter import HeadSplitter
from llm.attention.multi_head_attention import CausalSelfAttention
from llm.attention.projections import QKVProjection
from llm.attention.scaled_dot_product import ScaledDotProductAttention
from llm.config.model_config import ModelConfig


def test_fused_qkv_projection_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768, num_heads=12)
    qkv_proj = QKVProjection(config)

    assert qkv_proj.embedding_dim == 768
    assert qkv_proj.fused is True
    assert qkv_proj.c_attn.weight.shape == (2304, 768)

    x = torch.randn(4, 16, 768)
    query, key, value = qkv_proj(x)

    assert query.shape == (4, 16, 768)
    assert key.shape == (4, 16, 768)
    assert value.shape == (4, 16, 768)
    assert query.dtype == torch.float32


def test_separate_qkv_projection_forward_shape():
    attn_cfg = AttentionConfig(embedding_dim=256, num_heads=4, fused_qkv=False)
    qkv_proj = QKVProjection(attn_cfg)

    assert qkv_proj.fused is False
    assert qkv_proj.q_proj.weight.shape == (256, 256)
    assert qkv_proj.k_proj.weight.shape == (256, 256)
    assert qkv_proj.v_proj.weight.shape == (256, 256)

    x = torch.randn(2, 8, 256)
    query, key, value = qkv_proj(x)

    assert query.shape == (2, 8, 256)
    assert key.shape == (2, 8, 256)
    assert value.shape == (2, 8, 256)


def test_qkv_projection_invalid_shape():
    config = ModelConfig(embedding_dim=768)
    qkv_proj = QKVProjection(config)

    x_1d = torch.randn(768)
    with pytest.raises(InvalidAttentionError):
        qkv_proj(x_1d)

    x_mismatch = torch.randn(4, 16, 512)
    with pytest.raises(InvalidAttentionError):
        qkv_proj(x_mismatch)


def test_head_splitter_and_merger():
    batch_size, seq_len, d_model, num_heads = 4, 16, 256, 4
    x = torch.randn(batch_size, seq_len, d_model)

    x_heads = HeadSplitter.split(x, num_heads)
    assert x_heads.shape == (4, 4, 16, 64)

    x_merged = HeadMerger.merge(x_heads)
    assert x_merged.shape == (4, 16, 256)
    assert torch.equal(x, x_merged)


def test_causal_mask():
    seq_len = 8
    mask = CausalMask.generate(seq_len)

    assert mask.shape == (1, 1, 8, 8)
    assert mask.dtype == torch.bool

    mask_2d = mask[0, 0]
    for i in range(seq_len):
        for j in range(seq_len):
            if j <= i:
                assert mask_2d[i, j].item() is True
            else:
                assert mask_2d[i, j].item() is False


def test_scaled_dot_product_attention_causal():
    batch_size, num_heads, seq_len, head_dim = 2, 4, 8, 32
    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim)

    attn_engine = ScaledDotProductAttention(dropout=0.0)
    context, weights = attn_engine(q, k, v, is_causal=True)

    assert context.shape == (2, 4, 8, 32)
    assert weights.shape == (2, 4, 8, 8)

    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            assert torch.all(weights[:, :, i, j] == 0.0)


def test_causal_self_attention_forward():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=384, num_heads=6)
    attn = CausalSelfAttention(config)

    assert attn.embedding_dim == 384
    assert attn.num_heads == 6
    assert attn.head_dim == 64

    x = torch.randn(4, 16, 384)
    output, weights = attn(x, return_attn_weights=True)

    assert output.shape == (4, 16, 384)
    assert weights.shape == (4, 6, 16, 16)


def test_causal_self_attention_weights_save_load():
    config = AttentionConfig(embedding_dim=128, num_heads=4)
    attn_1 = CausalSelfAttention(config, seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = os.path.join(tmp_dir, "attn.pt")
        attn_1.save_weights(file_path)

        assert os.path.exists(file_path)

        attn_2 = CausalSelfAttention(config, seed=999)
        assert not torch.equal(attn_1.c_proj.weight, attn_2.c_proj.weight)

        attn_2.load_weights(file_path)
        assert torch.equal(attn_1.c_proj.weight, attn_2.c_proj.weight)
