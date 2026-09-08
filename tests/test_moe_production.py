"""
Production Test Suite for Nylon Sparse Mixture-of-Experts (MoE).

Verifies:
1. Strict Bitwise Regression: use_moe=False produces identical logits (torch.equal) and state_dict.
2. MoERouter Top-k gating, weight normalization, aux_loss, and router z-loss.
3. Capacity management & exact mathematical residual fallback:
   y = sum_{e in Admitted} w_e * Expert_e(x) + sum_{e in Overflow} w_e * x
4. Gradient separation: router receives gating gradients, active experts receive FFN gradients.
5. Selective layer placement (every_n_layers and explicit list).
"""

import math
import pytest
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from llm.feedforward import FeedForwardConfig, GPTFeedForward, MoEFeedForward, MoERouter
from llm.gpt.model import GPTModel
from llm.transformer.transformer_block import GPTTransformerBlock


class TestMoEProduction:
    """Test suite validating production MoE implementation."""

    def test_dense_backward_compatibility_state_dict(self):
        """Verify state_dict keys of dense model (use_moe=False) have zero MoE pollution."""
        config = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=2,
            num_heads=4,
            use_moe=False,
            seed=42,
        )
        model = GPTModel(config, seed=42)
        state_dict = model.state_dict()

        # Ensure no expert or router keys exist in dense model
        for key in state_dict.keys():
            assert "router" not in key, f"Found unexpected 'router' in dense state dict: {key}"
            assert "experts" not in key, f"Found unexpected 'experts' in dense state dict: {key}"
            assert "mlp" in key or "attn" in key or "ln" in key or "embedding" in key or "lm_head" in key

    def test_dense_bitwise_reproducibility(self):
        """Verify bitwise identical outputs across two independent dense models with same seed."""
        config = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=2,
            num_heads=4,
            activation="swiglu",
            use_moe=False,
            seed=123,
        )
        model_a = GPTModel(config, seed=123)
        model_b = GPTModel(config, seed=123)
        model_a.eval()
        model_b.eval()

        input_ids = torch.randint(0, config.vocab_size, (2, 16))
        with torch.no_grad():
            logits_a = model_a(input_ids)
            logits_b = model_b(input_ids)

        assert torch.equal(logits_a, logits_b), "Dense model outputs are not bitwise identical!"

    def test_moe_router_top_k_and_losses(self):
        """Verify router produces valid top-k weights, indices, aux_loss, and z_loss."""
        d_model = 64
        num_experts = 8
        top_k = 2
        router = MoERouter(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            aux_loss_coef=0.01,
            z_loss_coef=0.001,
        )

        batch_size = 4
        seq_len = 16
        x = torch.randn(batch_size, seq_len, d_model)
        top_weights, top_indices, metrics = router(x)

        num_tokens = batch_size * seq_len
        assert top_weights.shape == (num_tokens, top_k)
        assert top_indices.shape == (num_tokens, top_k)

        # Weights must sum to 1.0 per token
        weight_sums = top_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

        # Indices must be in [0, num_experts - 1]
        assert (top_indices >= 0).all()
        assert (top_indices < num_experts).all()

        # Telemetry check
        assert "aux_loss" in metrics and metrics["aux_loss"].item() > 0.0
        assert "z_loss" in metrics and metrics["z_loss"].item() >= 0.0
        assert "routing_entropy" in metrics and metrics["routing_entropy"].item() > 0.0
        assert "expert_load_std" in metrics

    def test_moe_capacity_overflow_residual_fallback(self):
        """
        Verify exact mathematical formulation for overflow:
        Tokens exceeding capacity must bypass the expert with w_e * x fallback.
        """
        d_model = 64
        num_experts = 4
        top_k = 1  # Route to single expert to isolate overflow

        config = FeedForwardConfig(
            embedding_dim=d_model,
            mlp_hidden_dim=128,
            activation="gelu",
            dropout=0.0,
        )

        # Force very small capacity factor so tokens MUST overflow
        # With 10 tokens and 4 experts, expected = 10 / 4 = 2.5 tokens
        # capacity = ceil(0.5 * 2.5) = 2 tokens max per expert!
        moe = MoEFeedForward(
            config=config,
            num_experts=num_experts,
            top_k=top_k,
            capacity_factor=0.5,
            seed=42,
        )
        moe.eval()

        # Make router always select expert 0 by setting positive weights and positive x
        with torch.no_grad():
            moe.router.gate.weight.zero_()
            moe.router.gate.weight[0].fill_(1.0)  # High positive logit for expert 0

        num_tokens = 10
        # Positive input so flat_x @ weight[0] is strictly positive for all tokens
        x = torch.ones(1, num_tokens, d_model) * 0.5

        with torch.no_grad():
            out = moe(x)

        # Out of 10 tokens, capacity is ceil(0.5 * (1 * 10 / 4)) = 2 tokens!
        # First 2 tokens are processed by Expert 0.
        # Remaining 8 tokens must receive EXACT fallback: 1.0 * x (since top_k=1, weight=1.0)
        expected_overflow = x[0, 2:]  # tokens 2 through 9
        actual_overflow = out[0, 2:]

        assert torch.allclose(actual_overflow, expected_overflow, atol=1e-5), (
            "Overflow tokens did not receive exact w_e * x residual fallback!"
        )
        assert moe.last_metrics["overflow_rate"].item() > 0.0

    def test_moe_gradient_separation(self):
        """Verify active experts receive FFN gradients while router receives gating gradients."""
        d_model = 64
        num_experts = 4
        config = FeedForwardConfig(
            embedding_dim=d_model,
            mlp_hidden_dim=128,
            activation="swiglu",
            dropout=0.0,
        )
        moe = MoEFeedForward(
            config=config,
            num_experts=num_experts,
            top_k=2,
            capacity_factor=2.0,
            seed=42,
        )
        moe.train()

        x = torch.randn(2, 8, d_model, requires_grad=True)
        out = moe(x)
        loss = out.sum() + moe.last_metrics["aux_loss"] + moe.last_metrics["z_loss"]
        loss.backward()

        # 1. Router must receive gradients
        assert moe.router.gate.weight.grad is not None
        assert not torch.isnan(moe.router.gate.weight.grad).any()
        assert moe.router.gate.weight.grad.abs().sum() > 0

        # 2. At least one expert must receive gradients
        expert_grads = [
            expert.w_gate.weight.grad is not None and expert.w_gate.weight.grad.abs().sum() > 0
            for expert in moe.experts
        ]
        assert any(expert_grads), "No experts received gradients!"

    def test_selective_moe_layers_in_gpt_model(self):
        """Verify selective layer placement (e.g. every 2 layers)."""
        config = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=4,
            num_heads=4,
            use_moe=True,
            num_experts=4,
            top_k_experts=2,
            moe_every_n_layers=2,  # layers 0 and 2 are MoE; layers 1 and 3 are dense
            seed=42,
        )
        model = GPTModel(config, seed=42)

        assert model.blocks[0].is_moe is True
        assert isinstance(model.blocks[0].mlp, MoEFeedForward)

        assert model.blocks[1].is_moe is False
        assert isinstance(model.blocks[1].mlp, GPTFeedForward)

        assert model.blocks[2].is_moe is True
        assert isinstance(model.blocks[2].mlp, MoEFeedForward)

        assert model.blocks[3].is_moe is False
        assert isinstance(model.blocks[3].mlp, GPTFeedForward)

        # Test forward pass and get_moe_losses
        input_ids = torch.randint(0, config.vocab_size, (2, 16))
        logits = model(input_ids)
        assert logits.shape == (2, 16, config.vocab_size)

        moe_losses = model.get_moe_losses()
        assert "aux_loss" in moe_losses
        assert "z_loss" in moe_losses
        assert "total_moe_loss" in moe_losses
        assert moe_losses["total_moe_loss"].item() > 0.0

    def test_upcycle_dense_to_moe(self, tmp_path):
        """Verify upcycling dense checkpoint to MoE checkpoint and loading it."""
        from cli.pretraining.upcycle_dense_to_moe import upcycle_dense_to_moe

        dense_config = ModelConfig(
            vocab_size=500,
            context_length=32,
            embedding_dim=64,
            num_layers=2,
            num_heads=2,
            use_moe=False,
            seed=42,
        )
        dense_model = GPTModel(dense_config, seed=42)
        dense_path = str(tmp_path / "dense.pt")
        moe_path = str(tmp_path / "moe.pt")

        torch.save({"state_dict": dense_model.state_dict()}, dense_path)

        upcycle_dense_to_moe(
            input_checkpoint_path=dense_path,
            output_checkpoint_path=moe_path,
            num_experts=4,
            top_k_experts=2,
            every_n_layers=1,
            noise_std=0.0,
        )

        moe_config = ModelConfig(
            vocab_size=500,
            context_length=32,
            embedding_dim=64,
            num_layers=2,
            num_heads=2,
            use_moe=True,
            num_experts=4,
            top_k_experts=2,
            moe_every_n_layers=1,
            seed=42,
        )
        moe_model = GPTModel(moe_config, seed=42)
        loaded = torch.load(moe_path, map_location="cpu")
        moe_model.load_state_dict(loaded["state_dict"])

        # Forward pass with loaded upcycled model
        input_ids = torch.randint(0, 500, (1, 8))
        logits = moe_model(input_ids)
        assert logits.shape == (1, 8, 500)

