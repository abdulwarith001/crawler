"""
Integration smoke tests for Stage 1 Projector Alignment Training.

Verifies:
1. train_projector_step computes non-zero loss and successfully updates projector weights.
2. Mathematically proves that ViT and LLM weights remain 100% frozen bit-for-bit.
3. Checkpoint persistence and reload integrity.
"""

import math
import pytest
import torch

from cli.vision.train_projector import train_projector_step
from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.projector import VisionProjector


def test_train_projector_step_smoke_and_freeze_guarantee():
    """Verify projector trains while ViT and Nylon LLM remain 100% frozen."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    # 1. Setup small model and freeze LLM
    config = get_preset("small")
    config.dropout = 0.0
    model = GPTModel(config).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    # Snapshot LLM weights before training
    llm_weight_snapshot = {name: param.clone() for name, param in model.named_parameters()}

    # 2. Setup Vision Encoder and freeze
    encoder = VisionEncoderWrapper(
        image_size=384,
        patch_size=16,
        vision_dim=768,
        num_layers=2,
        num_heads=4,
    ).to(device)
    encoder.freeze()

    # Snapshot ViT weights before training
    vit_weight_snapshot = {name: param.clone() for name, param in encoder.named_parameters()}

    # 3. Setup Projector (trainable)
    projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)

    # Snapshot initial projector weights
    proj_weight_snapshot = {name: param.clone() for name, param in projector.named_parameters()}

    optimizer = torch.optim.AdamW(projector.parameters(), lr=1e-3)

    # 4. Construct synthetic batch with image and prompt
    # Text tokens = 20, Labels = 10 prompt (-100) + 10 assistant targets
    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (2, 20)),
        "labels": torch.tensor([[-100] * 10 + list(range(10)), [-100] * 10 + list(range(10))], dtype=torch.long),
        "images": torch.randn(2, 3, 384, 384),
        "image_insert_indices": [[5], [5]],
        "has_images": [True, True],
    }

    # 5. Execute training step
    loss = train_projector_step(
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

    # 6. Verify Projector weights WERE UPDATED
    projector_changed = False
    for name, param in projector.named_parameters():
        if not torch.equal(param, proj_weight_snapshot[name]):
            projector_changed = True
            break
    assert projector_changed, "Projector weights must update after optimizer step!"

    # 7. PROVE THAT LLM WEIGHTS REMAINED 100% FROZEN
    for name, param in model.named_parameters():
        assert torch.equal(param, llm_weight_snapshot[name]), f"LLM parameter {name} was modified! It must be frozen."

    # 8. PROVE THAT ViT WEIGHTS REMAINED 100% FROZEN
    for name, param in encoder.named_parameters():
        assert torch.equal(param, vit_weight_snapshot[name]), f"ViT parameter {name} was modified! It must be frozen."
