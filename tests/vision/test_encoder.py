"""
Unit tests for VisionEncoderWrapper module.

Verifies:
1. Shape transformation: (B, 3, 384, 384) -> (B, 576, 768).
2. Parameter freezing and unfreezing guarantees for Stage 1 vs Stage 2 training.
"""

import pytest
import torch

from llm.vision.encoder import VisionEncoderWrapper


def test_vision_encoder_shape_and_freeze():
    """Verify input image produces 576 patches and freeze() locks all weights."""
    encoder = VisionEncoderWrapper(
        image_size=384,
        patch_size=16,
        vision_dim=768,
        num_layers=2,  # Lightweight for fast unit testing
        num_heads=4,
    )

    # Synthetic image batch: (B=2, 3, 384, 384)
    images = torch.randn(2, 3, 384, 384)

    output = encoder(images)
    # Expected patches: (384 / 16) ** 2 = 576
    assert output.shape == (2, 576, 768)

    # Verify freeze locks all parameters
    encoder.freeze()
    for name, param in encoder.named_parameters():
        assert not param.requires_grad, f"Parameter {name} remained trainable after freeze()"

    # Verify unfreeze unlocks parameters
    encoder.unfreeze()
    for name, param in encoder.named_parameters():
        assert param.requires_grad, f"Parameter {name} was not unlocked after unfreeze()"
