"""
Unit tests for VisionProjector module.

Verifies:
1. Exact parameter count: 10,489,856 parameters (~10.49M).
2. End-to-end forward pass: (B, 576, 768) -> (B, 144, 2048).
3. Gradient propagation and backpropagation.
"""

import pytest
import torch

from llm.vision.projector import VisionProjector


def test_vision_projector_parameter_count():
    """Verify exact parameter count matches mathematical calculation: 10,489,856."""
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=2048, use_spatial_merge=True)

    # Layer 1: Linear(3072, 2048, bias=True) -> 3072 * 2048 + 2048 = 6,293,504
    # Layer 2: Linear(2048, 2048, bias=True) -> 2048 * 2048 + 2048 = 4,196,352
    # Total: 6,293,504 + 4,196,352 = 10,489,856
    expected_params = (3072 * 2048 + 2048) + (2048 * 2048 + 2048)

    assert projector.num_parameters == expected_params == 10489856


def test_vision_projector_forward_and_gradients():
    """Verify forward shape transformation and successful backward gradient flow."""
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=2048, use_spatial_merge=True)

    # Synthetic ViT patch features: (B=2, S=576, D=768)
    visual_features = torch.randn(2, 576, 768, requires_grad=True)

    output = projector(visual_features)

    # Output shape: (B=2, 144 visual tokens, 2048 LLM dim)
    assert output.shape == (2, 144, 2048)

    # Verify backpropagation flows to all linear weights and input
    loss = output.sum()
    loss.backward()

    assert visual_features.grad is not None
    assert visual_features.grad.shape == visual_features.shape

    for name, param in projector.named_parameters():
        assert param.grad is not None, f"Parameter {name} did not receive gradients"
        assert not torch.isnan(param.grad).any(), f"Parameter {name} gradients contain NaN"
