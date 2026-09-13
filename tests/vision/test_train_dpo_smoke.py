"""
Integration smoke tests for Stage 3 Multimodal Direct Preference Optimization (MM-DPO).

Verifies:
1. Sequence log-probability extraction on multimodal sequences with spliced visual tokens.
2. MM-DPO loss computation with Bradley-Terry preference formulation and implicit rewards.
3. Policy model update guarantee:
   - Policy LoRA weights and Projector receive non-zero gradients and update.
   - Reference model weights remain 100% frozen bit-for-bit.
   - ViT encoder weights remain 100% frozen bit-for-bit.
4. Reward margin and preference accuracy telemetry calculation.
"""

import math
import pytest
import torch
import torch.nn as nn

from cli.vision.train_dpo import compute_multimodal_logps, train_dpo_step
from llm.config.defaults import get_preset
from llm.dpo.loss.dpo_loss import DPOLoss
from llm.gpt.model import GPTModel
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.lora import apply_lora_to_model, get_lora_parameters
from llm.vision.projector import VisionProjector


def test_multimodal_logps_extraction():
    """Verify log-probability extraction on a spliced multimodal sequence."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    config = get_preset("small")
    config.dropout = 0.0
    model = GPTModel(config).to(device)
    model.eval()

    dpo_loss_fn = DPOLoss(beta=0.1, length_normalization=True)

    # 144 visual tokens, 20 text tokens (10 prompt with -100, 10 target tokens)
    visual_tokens = torch.randn(2, 144, config.embedding_dim, device=device)
    input_ids = torch.randint(10, config.vocab_size - 10, (2, 20), device=device)
    labels = torch.tensor([[-100] * 10 + list(range(10)), [-100] * 10 + list(range(10))], dtype=torch.long, device=device)

    logps = compute_multimodal_logps(
        model=model,
        visual_tokens=visual_tokens,
        input_ids=input_ids,
        labels=labels,
        insert_indices=[[5], [5]],
        dpo_loss_fn=dpo_loss_fn,
        length_normalization=True,
    )

    assert logps.shape == (2,)
    assert not torch.isnan(logps).any()
    # Log-probabilities must be negative
    assert (logps < 0.0).all()


def test_train_dpo_step_smoke_and_freeze_guarantee():
    """Verifies DPO step updates policy LoRA+Projector while reference and ViT remain frozen."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    config = get_preset("small")
    config.dropout = 0.0

    # 1. Reference Model (100% frozen)
    ref_model = GPTModel(config).to(device)
    apply_lora_to_model(ref_model, rank=8, alpha=16.0)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()
    ref_model_snapshot = {name: param.clone() for name, param in ref_model.named_parameters()}

    ref_projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)
    for p in ref_projector.parameters():
        p.requires_grad = False
    ref_projector.eval()
    ref_proj_snapshot = {name: param.clone() for name, param in ref_projector.named_parameters()}

    # 2. Policy Model (Trainable LoRA + Projector)
    policy_model = GPTModel(config).to(device)
    apply_lora_to_model(policy_model, rank=8, alpha=16.0)
    policy_model.train()

    policy_projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)
    policy_projector.train()

    policy_proj_snapshot = {name: param.clone() for name, param in policy_projector.named_parameters()}
    policy_lora_snapshot = {
        name: param.clone() for name, param in policy_model.named_parameters() if "lora_" in name
    }
    policy_base_snapshot = {
        name: param.clone() for name, param in policy_model.named_parameters() if "lora_" not in name
    }

    # 3. Vision Encoder (100% frozen)
    encoder = VisionEncoderWrapper(
        image_size=384,
        patch_size=16,
        vision_dim=768,
        num_layers=2,
        num_heads=4,
    ).to(device)
    encoder.freeze()
    vit_snapshot = {name: param.clone() for name, param in encoder.named_parameters()}

    # 4. Optimizer & DPO Loss
    optimizer = torch.optim.AdamW([
        {"params": [p for p in policy_projector.parameters() if p.requires_grad], "lr": 1e-4},
        {"params": get_lora_parameters(policy_model), "lr": 2e-4},
    ])
    dpo_loss_fn = DPOLoss(beta=0.1, length_normalization=True)

    # 5. Synthetic Multimodal Preference Batch
    batch = {
        "chosen_input_ids": torch.randint(10, config.vocab_size - 10, (2, 20)),
        "chosen_labels": torch.tensor([[-100] * 10 + list(range(10)), [-100] * 10 + list(range(10))], dtype=torch.long),
        "rejected_input_ids": torch.randint(10, config.vocab_size - 10, (2, 20)),
        "rejected_labels": torch.tensor([[-100] * 10 + list(range(10)), [-100] * 10 + list(range(10))], dtype=torch.long),
        "images": torch.randn(2, 3, 384, 384),
        "image_insert_indices": [[5], [5]],
    }

    loss, metrics = train_dpo_step(
        policy_model=policy_model,
        reference_model=ref_model,
        policy_projector=policy_projector,
        reference_projector=ref_projector,
        encoder=encoder,
        batch=batch,
        dpo_loss_fn=dpo_loss_fn,
        optimizer=optimizer,
        device=device,
    )

    assert isinstance(loss, float)
    assert not math.isnan(loss)
    assert loss > 0.0

    assert "chosen_reward" in metrics
    assert "rejected_reward" in metrics
    assert "reward_margin" in metrics
    assert "accuracy" in metrics

    # 1. Policy LoRA parameters must have updated
    for name, param in policy_model.named_parameters():
        if "lora_" in name:
            assert not torch.equal(param, policy_lora_snapshot[name]), f"Policy LoRA {name} did not update"

    # 2. Policy Projector parameters must have updated
    for name, param in policy_projector.named_parameters():
        assert not torch.equal(param, policy_proj_snapshot[name]), f"Policy Projector {name} did not update"

    # 3. Policy Base LLM weights must be 100% frozen
    for name, param in policy_model.named_parameters():
        if "lora_" not in name:
            assert torch.equal(param, policy_base_snapshot[name]), f"Policy base {name} unexpectedly changed"

    # 4. Reference Model weights must be 100% frozen
    for name, param in ref_model.named_parameters():
        assert torch.equal(param, ref_model_snapshot[name]), f"Reference model {name} unexpectedly changed"

    # 5. Reference Projector must be 100% frozen
    for name, param in ref_projector.named_parameters():
        assert torch.equal(param, ref_proj_snapshot[name]), f"Reference projector {name} unexpectedly changed"

    # 6. ViT encoder must be 100% frozen
    for name, param in encoder.named_parameters():
        assert torch.equal(param, vit_snapshot[name]), f"ViT encoder {name} unexpectedly changed"
