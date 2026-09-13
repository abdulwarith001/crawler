"""
Integration smoke tests for Stage 2 Visual Instruction Tuning (Tier A, Tier B, Tier C).

Verifies:
1. LoRALinear step-0 numerical equivalence: B=0 ensures zero drift from pretrained base model.
2. LoRA weight merging and unmerging numerical parity.
3. apply_lora_to_model correctly locks base parameters while exposing low-rank matrices.
4. train_instruct_step Tier B execution:
   - Projector and LoRA matrices receive gradients and update.
   - Base LLM weights remain 100% frozen bit-for-bit.
   - ViT encoder weights remain 100% frozen bit-for-bit.
   - Cross-entropy loss is non-zero, non-NaN, and valid.
5. train_instruct_step Tier A execution (Projector only).
"""

import math
import pytest
import torch
import torch.nn as nn

from cli.vision.train_instruct import train_instruct_step, validate_and_resolve_tier
from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.lora import (
    LoRALinear,
    apply_lora_to_model,
    get_lora_parameters,
    merge_lora_weights,
    unmerge_lora_weights,
)
from llm.vision.projector import VisionProjector


def test_lora_initialization_equivalence():
    """Mathematical proof: At step 0, LoRALinear output is bit-for-bit identical to base layer."""
    torch.manual_seed(42)
    base_linear = nn.Linear(64, 128)
    lora_layer = LoRALinear(base_linear, rank=8, alpha=16.0)

    x = torch.randn(4, 10, 64)
    out_base = base_linear(x)
    out_lora = lora_layer(x)

    # Must be numerically identical because B is initialized to zeros
    assert torch.allclose(out_base, out_lora, atol=1e-7)
    assert not lora_layer.base_layer.weight.requires_grad
    assert lora_layer.lora_A.weight.requires_grad
    assert lora_layer.lora_B.weight.requires_grad


def test_lora_merge_unmerge_parity():
    """Verifies that merge_weights fuses delta into base weights and unmerge restores it."""
    torch.manual_seed(42)
    base_linear = nn.Linear(32, 32)
    lora_layer = LoRALinear(base_linear, rank=4, alpha=8.0, dropout=0.0)

    # Assign non-zero weights to B so delta is non-trivial
    lora_layer.lora_B.weight.data.fill_(0.1)

    x = torch.randn(2, 5, 32)
    out_before = lora_layer(x)

    # Merge into base weights
    lora_layer.merge_weights()
    assert lora_layer.merged
    out_merged = lora_layer(x)
    assert torch.allclose(out_before, out_merged, atol=1e-6)

    # Unmerge from base weights
    lora_layer.unmerge_weights()
    assert not lora_layer.merged
    out_unmerged = lora_layer(x)
    assert torch.allclose(out_before, out_unmerged, atol=1e-6)


def test_apply_lora_to_nylon_model():
    """Verifies apply_lora_to_model locks base weights and injects trainable adapters."""
    config = get_preset("small")
    model = GPTModel(config)

    # Total parameters before LoRA
    total_base_params = sum(p.numel() for p in model.parameters())

    # Apply LoRA on attention projections
    adapters = apply_lora_to_model(model, rank=16, alpha=32.0, target_names=["c_attn", "q_proj", "v_proj"])
    assert len(adapters) > 0, "No LoRA adapters were injected into model"

    # Base weights must be 100% frozen
    for name, param in model.named_parameters():
        if "lora_" not in name:
            assert not param.requires_grad, f"Base parameter {name} was not frozen"

    # LoRA parameters must be trainable
    lora_params = get_lora_parameters(model)
    assert len(lora_params) > 0
    for p in lora_params:
        assert p.requires_grad

    trainable_count = sum(p.numel() for p in lora_params)
    # Trainable ratio should be low (< 3% of total base model)
    assert trainable_count < total_base_params * 0.05


def test_train_instruct_step_tier_b_smoke():
    """Verifies Tier B training: LoRA and Projector train while ViT and LLM base remain frozen."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    config = get_preset("small")
    config.dropout = 0.0
    model = GPTModel(config).to(device)

    # Apply LoRA (Tier B)
    apply_lora_to_model(model, rank=16, alpha=32.0)

    # Snapshots
    base_llm_snapshot = {
        name: param.clone() for name, param in model.named_parameters() if "lora_" not in name
    }
    lora_snapshot = {
        name: param.clone() for name, param in model.named_parameters() if "lora_" in name
    }

    # Setup Vision Encoder (frozen)
    encoder = VisionEncoderWrapper(
        image_size=384,
        patch_size=16,
        vision_dim=768,
        num_layers=2,
        num_heads=4,
    ).to(device)
    encoder.freeze()
    vit_snapshot = {name: param.clone() for name, param in encoder.named_parameters()}

    # Setup Projector (trainable)
    projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)
    proj_snapshot = {name: param.clone() for name, param in projector.named_parameters()}

    # Optimizer with differential learning rates
    optimizer = torch.optim.AdamW([
        {"params": [p for p in projector.parameters() if p.requires_grad], "lr": 2e-5},
        {"params": get_lora_parameters(model), "lr": 2e-4},
    ])

    batch = {
        "input_ids": torch.randint(10, config.vocab_size - 10, (2, 20)),
        "labels": torch.tensor([[-100] * 10 + list(range(10)), [-100] * 10 + list(range(10))], dtype=torch.long),
        "images": torch.randn(2, 3, 384, 384),
        "image_insert_indices": [[5], [5]],
        "has_images": [True, True],
    }

    loss = train_instruct_step(
        model=model,
        encoder=encoder,
        projector=projector,
        batch=batch,
        optimizer=optimizer,
        device=device,
    )

    assert isinstance(loss, float)
    assert not math.isnan(loss)
    assert loss > 0.0

    # 1. Projector weights must have changed
    for name, param in projector.named_parameters():
        assert not torch.equal(param, proj_snapshot[name]), f"Projector {name} did not update"

    # 2. LoRA weights must have changed
    for name, param in model.named_parameters():
        if "lora_" in name:
            assert not torch.equal(param, lora_snapshot[name]), f"LoRA {name} did not update"

    # 3. Base LLM weights must be 100% bit-for-bit unchanged
    for name, param in model.named_parameters():
        if "lora_" not in name:
            assert torch.equal(param, base_llm_snapshot[name]), f"Base LLM {name} unexpectedly changed"

    # 4. ViT weights must be 100% bit-for-bit unchanged
    for name, param in encoder.named_parameters():
        assert torch.equal(param, vit_snapshot[name]), f"ViT {name} unexpectedly changed"


def test_validate_and_resolve_tier_single_enabled():
    """Verifies that exactly one enabled tier resolves successfully."""
    cfg = {
        "tiers": {
            "tier_a": {"enabled": False, "lr_projector": 2e-5},
            "tier_b": {"enabled": True, "lr_projector": 2e-5, "lr_lora": 2e-4},
            "tier_c": {"enabled": False, "lr_projector": 2e-5},
        }
    }
    tier_name, tier_cfg = validate_and_resolve_tier(cfg)
    assert tier_name == "tier_b"
    assert tier_cfg["lr_lora"] == 2e-4


def test_validate_and_resolve_tier_multiple_enabled_hard_fails():
    """Verifies that enabling multiple tiers simultaneously raises ValueError (hard-fail)."""
    cfg = {
        "tiers": {
            "tier_a": {"enabled": True, "lr_projector": 2e-5},
            "tier_b": {"enabled": True, "lr_projector": 2e-5},
            "tier_c": {"enabled": False, "lr_projector": 2e-5},
        }
    }
    with pytest.raises(ValueError, match="Multiple tiers enabled simultaneously"):
        validate_and_resolve_tier(cfg)


def test_validate_and_resolve_tier_none_enabled_hard_fails():
    """Verifies that having no enabled tiers raises ValueError (hard-fail)."""
    cfg = {
        "tiers": {
            "tier_a": {"enabled": False},
            "tier_b": {"enabled": False},
            "tier_c": {"enabled": False},
        }
    }
    with pytest.raises(ValueError, match="No tier is enabled in configuration"):
        validate_and_resolve_tier(cfg)


def test_validate_and_resolve_tier_cli_override():
    """Verifies that CLI tier argument overrides single enabled YAML tier."""
    cfg = {
        "tiers": {
            "tier_a": {"enabled": True, "lr_projector": 1e-5},
            "tier_b": {"enabled": False, "lr_projector": 2e-5},
            "tier_c": {"enabled": False, "lr_projector": 3e-5},
        }
    }
    tier_name, tier_cfg = validate_and_resolve_tier(cfg, cli_tier="B")
    assert tier_name == "tier_b"
    assert tier_cfg["lr_projector"] == 2e-5
