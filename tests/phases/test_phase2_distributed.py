"""
Unit and Integration tests for Phase 2 Distributed Training & Memory Infrastructure:
- Z-Loss Regularization
- WSD (Warmup-Stable-Decay) Learning Rate Scheduler
- Activation / Gradient Checkpointing
- Model FLOPs Utilization (MFU) Estimators & FSDP Distributed Wrappers
"""

import pytest
import torch
import torch.nn as nn

from llm.config import ModelConfig, get_preset
from llm.gpt import GPTModel
from llm.loss import GPTCrossEntropyLoss, LossConfig
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler import SchedulerFactory, WSDScheduler
from llm.trainer.benchmark import TrainerBenchmark
from llm.trainer.distributed import (
    apply_activation_checkpointing_to_model,
    unwrap_model,
    wrap_distributed_model,
)


class TestZLossRegularization:
    """Tests for Z-Loss auxiliary logit regularization."""

    def test_z_loss_penalty_increases_with_large_logits(self):
        loss_no_z = GPTCrossEntropyLoss(z_loss_weight=0.0)
        loss_with_z = GPTCrossEntropyLoss(z_loss_weight=1e-3)

        logits = torch.randn(2, 8, 100) * 5.0
        targets = torch.randint(0, 100, (2, 8))

        val_no_z = loss_no_z(logits, targets)
        val_with_z = loss_with_z(logits, targets)

        assert val_with_z > val_no_z
        # Difference should equal z_loss component
        log_z = torch.logsumexp(logits.view(-1, 100), dim=-1)
        expected_z_loss = 1e-3 * torch.mean(log_z ** 2)
        assert torch.allclose(val_with_z - val_no_z, expected_z_loss, atol=1e-5)

    def test_z_loss_backward_gradient_flow(self):
        loss_fn = GPTCrossEntropyLoss(z_loss_weight=1e-4)
        logits = torch.randn(2, 4, 50, requires_grad=True)
        targets = torch.randint(0, 50, (2, 4))

        loss = loss_fn(logits, targets)
        loss.backward()

        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()
        assert not torch.isinf(logits.grad).any()


class TestWSDScheduler:
    """Tests for Warmup-Stable-Decay (WSD) Learning Rate Scheduler."""

    def test_wsd_three_phases(self):
        param = nn.Parameter(torch.zeros(10))
        opt = torch.optim.AdamW([param], lr=1e-3)

        sched = WSDScheduler(
            optimizer=opt,
            max_learning_rate=1e-3,
            min_learning_rate=1e-4,
            warmup_steps=100,
            total_training_steps=1000,
            decay_ratio=0.2,  # 20% decay -> decay starts at step 800
        )

        # 1. Warmup Phase (0 to 100)
        lr_0 = sched.calculate_lr(0)
        lr_50 = sched.calculate_lr(50)
        lr_100 = sched.calculate_lr(100)
        assert lr_0 == 1e-4
        assert 1e-4 < lr_50 < 1e-3
        assert math_close(lr_100, 1e-3)

        # 2. Stable Phase (101 to 800)
        lr_200 = sched.calculate_lr(200)
        lr_500 = sched.calculate_lr(500)
        lr_800 = sched.calculate_lr(800)
        assert math_close(lr_200, 1e-3)
        assert math_close(lr_500, 1e-3)
        assert math_close(lr_800, 1e-3)

        # 3. Decay Phase (801 to 1000)
        lr_900 = sched.calculate_lr(900)
        lr_1000 = sched.calculate_lr(1000)
        assert 1e-4 < lr_900 < 1e-3
        assert math_close(lr_1000, 1e-4)

        # 4. Floor Phase (> 1000)
        lr_1100 = sched.calculate_lr(1100)
        assert lr_1100 == 1e-4

    def test_scheduler_factory_wsd(self):
        param = nn.Parameter(torch.zeros(10))
        opt = torch.optim.AdamW([param], lr=3e-4)
        sched = SchedulerFactory.create(optimizer=opt, strategy="wsd")
        assert isinstance(sched, WSDScheduler)


class TestActivationCheckpointingAndFSDP:
    """Tests for activation checkpointing and distributed wrapping."""

    def test_apply_activation_checkpointing(self):
        config = ModelConfig(
            vocab_size=1000,
            context_length=32,
            embedding_dim=128,
            num_layers=3,
            num_heads=4,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
        )
        model = GPTModel(config)

        # Apply activation checkpointing
        checkpointed_model = apply_activation_checkpointing_to_model(model)
        assert checkpointed_model is not None

        # Run forward and backward pass to verify memory checkpointing works
        input_ids = torch.randint(0, 1000, (2, 16))
        logits = checkpointed_model(input_ids)
        loss = logits.sum()
        loss.backward()

        # Verify all parameters received valid gradients
        for name, param in checkpointed_model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()

    def test_wrap_and_unwrap_model(self):
        config = ModelConfig(embedding_dim=64, num_layers=2, num_heads=2)
        model = GPTModel(config)
        device = torch.device("cpu")

        wrapped = wrap_distributed_model(
            model=model,
            device=device,
            use_fsdp=False,
            activation_checkpointing=True,
        )
        unwrapped = unwrap_model(wrapped)
        assert isinstance(unwrapped, GPTModel)


class TestMFUAndFlopsEstimation:
    """Tests for Model FLOPs Utilization and FLOPs estimators."""

    def test_estimate_flops_3b_model(self):
        config = get_preset("3b")
        flops_per_token = TrainerBenchmark.estimate_flops_per_token(config)
        # For ~3.05B params and 4096 context, FLOPs/token ~ 6 * 3.05e9 + attention FLOPs ~ 2.28e10 FLOPs
        assert 1.8e10 <= flops_per_token <= 2.5e10

    def test_calculate_mfu_ratio(self):
        config = get_preset("3b")
        # Simulate 2,000,000 tokens/sec across 64 H100 GPUs (989 TFLOPs each)
        mfu = TrainerBenchmark.calculate_mfu(
            model_config=config,
            tokens_per_second=1_500_000,
            peak_flops_per_gpu=989e12,
            world_size=64,
        )
        # Expected MFU around ~44%
        assert 0.35 <= mfu <= 0.55


def math_close(a: float, b: float, atol: float = 1e-6) -> bool:
    return abs(a - b) <= atol
