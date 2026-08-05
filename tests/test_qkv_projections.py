"""
Unit tests for QKVProjection module.
"""

import pytest
import torch
from llm.attention.config import AttentionConfig
from llm.attention.exceptions import InvalidAttentionError
from llm.attention.projections import QKVProjection
from llm.config.model_config import ModelConfig


def test_fused_qkv_projection_forward_shape():
    config = ModelConfig(vocab_size=32000, context_length=512, embedding_dim=768, num_heads=12)
    qkv_proj = QKVProjection(config)

    assert qkv_proj.embedding_dim == 768
    assert qkv_proj.fused is True
    assert qkv_proj.c_attn.weight.shape == (2304, 768)  # 3 * 768 = 2304

    # Input activation batch (4, 16, 768)
    x = torch.randn(4, 16, 768)
    query, key, value = qkv_proj(x)

    # Expected Q, K, V output shapes (4, 16, 768)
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
