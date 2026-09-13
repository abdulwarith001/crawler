"""
Unit and Integration tests for Phase 1 Architecture Modernizations:
- GPTRMSNorm
- SwiGLU FeedForward Networks
- Rotary Positional Embeddings (RoPE)
- Grouped-Query Attention (GQA)
- Modern 3B, 1B, and 500M Presets & End-to-End GPTModel execution
"""

import pytest
import torch
import torch.nn as nn

from llm.attention import AttentionConfig, CausalSelfAttention, QKVProjection
from llm.config import ModelConfig, get_preset
from llm.feedforward import FeedForwardConfig, GPTFeedForward
from llm.gpt import GPTModel
from llm.normalization import GPTRMSNorm, GPTLayerNorm
from llm.positional_embedding import RotaryEmbedding, apply_rotary_pos_emb


class TestGPTRMSNorm:
    """Tests for RMSNorm implementation."""

    def test_rmsnorm_forward_shape(self):
        norm = GPTRMSNorm(config=256, eps=1e-6)
        x = torch.randn(2, 16, 256)
        out = norm(x)
        assert out.shape == (2, 16, 256)
        assert norm.bias is None
        assert norm.weight.shape == (256,)

    def test_rmsnorm_numerical_properties(self):
        eps = 1e-6
        norm = GPTRMSNorm(config=128, eps=eps)
        x = torch.randn(4, 32, 128) * 10.0
        out = norm(x)
        
        # Manually compute RMS
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
        expected = (x / rms) * norm.weight
        assert torch.allclose(out, expected, atol=1e-5)

    def test_gpt_layer_norm_dispatch_rmsnorm(self):
        config = ModelConfig(embedding_dim=128, norm_type="rmsnorm", num_heads=4, num_layers=2)
        ln = GPTLayerNorm(config)
        assert ln.is_rms is True
        x = torch.randn(2, 8, 128)
        out = ln(x)
        assert out.shape == (2, 8, 128)


class TestSwiGLUFeedForward:
    """Tests for SwiGLU FeedForward Networks."""

    def test_swiglu_projections_and_forward(self):
        config = ModelConfig(
            embedding_dim=256,
            mlp_hidden_dim=688,
            activation="swiglu",
            bias=False,
            num_heads=4,
            num_layers=2,
        )
        ffn = GPTFeedForward(config)
        assert ffn.is_swiglu is True
        assert hasattr(ffn, "w_gate")
        assert hasattr(ffn, "w_up")
        assert hasattr(ffn, "w_down")
        assert ffn.w_gate.bias is None
        assert ffn.w_gate.weight.shape == (688, 256)
        assert ffn.w_up.weight.shape == (688, 256)
        assert ffn.w_down.weight.shape == (256, 688)

        x = torch.randn(2, 16, 256)
        out = ffn(x)
        assert out.shape == (2, 16, 256)


class TestRoPE:
    """Tests for Rotary Positional Embeddings."""

    def test_rotary_embedding_cache_and_apply(self):
        rope = RotaryEmbedding(dim=64, max_seq_len=128, theta=1000000.0)
        q = torch.randn(2, 8, 32, 64)
        k = torch.randn(2, 2, 32, 64)

        cos, sin = rope(q, seq_len=32)
        assert cos.shape == (1, 1, 32, 64)
        assert sin.shape == (1, 1, 32, 64)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        # Ensure values were actually transformed
        assert not torch.allclose(q_rot, q)
        assert not torch.allclose(k_rot, k)


class TestGroupedQueryAttention:
    """Tests for Grouped-Query Attention (GQA)."""

    def test_gqa_projections(self):
        config = AttentionConfig(
            embedding_dim=256,
            num_heads=8,
            num_kv_heads=2,
            context_length=64,
        )
        assert config.is_gqa is True
        assert config.num_queries_per_kv == 4
        assert config.head_dim == 32

        proj = QKVProjection(config)
        assert proj.fused is False
        assert proj.q_proj.weight.shape == (256, 256)
        assert proj.k_proj.weight.shape == (64, 256)  # 2 * 32 = 64
        assert proj.v_proj.weight.shape == (64, 256)

        x = torch.randn(2, 16, 256)
        q, k, v = proj(x)
        assert q.shape == (2, 16, 256)
        assert k.shape == (2, 16, 64)
        assert v.shape == (2, 16, 64)

    def test_gqa_attention_forward(self):
        config = ModelConfig(
            embedding_dim=256,
            num_heads=8,
            num_kv_heads=2,
            context_length=64,
            rotary_embeddings=True,
            rope_theta=1000000.0,
            num_layers=2,
        )
        attn = CausalSelfAttention(config)
        assert attn.is_gqa is True
        assert attn.num_kv_heads == 2

        x = torch.randn(2, 16, 256)
        out = attn(x)
        assert out.shape == (2, 16, 256)


class TestModernPresetsAndFullModel:
    """Tests for 500M, 1B, and 3B Presets and end-to-end forward passes."""

    def test_3b_preset_parameter_count(self):
        config = get_preset("3b")
        assert config.embedding_dim == 2560
        assert config.num_layers == 36
        assert config.num_heads == 32
        assert config.num_kv_heads == 8
        assert config.activation == "swiglu"
        assert config.norm_type == "rmsnorm"
        assert config.rotary_embeddings is True
        assert config.bias is False

        params_info = config.estimate_parameters()
        total_params = params_info["total_parameters"]
        # ~3.05 Billion parameters
        assert 2.9e9 <= total_params <= 3.2e9

    def test_500m_and_1b_presets(self):
        p500m = get_preset("500m")
        p1b = get_preset("1b")
        assert 3.5e8 <= p500m.estimate_parameters()["total_parameters"] <= 6.0e8
        assert 9.0e8 <= p1b.estimate_parameters()["total_parameters"] <= 1.4e9
        assert p1b.estimate_parameters()["all_layers_total"] == 1082228736

    def test_5b_preset_parameter_count(self):
        p5b = get_preset("5b")
        assert p5b.embedding_dim == 3584
        assert p5b.num_layers == 32
        assert p5b.num_heads == 28
        assert p5b.num_kv_heads == 4
        assert p5b.activation == "swiglu"
        assert p5b.norm_type == "rmsnorm"
        assert p5b.rotary_embeddings is True
        total_params = p5b.estimate_parameters()["total_parameters"]
        # ~5.03 Billion parameters
        assert 4.8e9 <= total_params <= 5.4e9

    def test_end_to_end_modern_gpt_model_forward(self):
        # Small miniature configuration with ALL modern Phase 1 components enabled
        config = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=3,
            num_heads=4,
            num_kv_heads=2,
            mlp_hidden_dim=384,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
            rope_theta=1000000.0,
            bias=False,
            tie_embeddings=False,
        )
        model = GPTModel(config)
        assert model.embedding_stack.pos_emb is None  # RoPE active

        input_ids = torch.randint(0, 1000, (2, 16))
        logits = model(input_ids)
        assert logits.shape == (2, 16, 1000)
        assert not torch.isnan(logits).any()
