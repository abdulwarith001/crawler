"""
Unit tests for 2D Spatial Merging (SpatialMerge2x2).

Verifies:
1. Exact shape transformation: (B, 576, 768) -> (B, 144, 3072)
2. Deterministic row-major pixel-shuffle ordering:
   Adjacent 2x2 patches [top-left, top-right, bottom-left, bottom-right] are concatenated correctly.
"""

import pytest
import torch

from llm.vision.projector import SpatialMerge2x2


def test_spatial_merge_shape_transformation():
    """Verify 24x24=576 patches of 768-dim merge to 12x12=144 tokens of 3072-dim."""
    merger = SpatialMerge2x2(grid_size=24, vision_dim=768)
    x = torch.randn(2, 576, 768)

    merged = merger(x)
    assert merged.shape == (2, 144, 3072), f"Expected shape (2, 144, 3072), got {merged.shape}"


def test_spatial_merge_row_major_ordering():
    """Verify exact 2x2 patch concatenation math using deterministic synthetic tensors."""
    # Test with 4x4 grid (16 tokens) -> merges to 2x2 grid (4 tokens) with dim=1
    merger = SpatialMerge2x2(grid_size=4, vision_dim=1)

    # Values 0..15 on a 4x4 grid:
    #  [ 0,  1,  2,  3]
    #  [ 4,  5,  6,  7]
    #  [ 8,  9, 10, 11]
    #  [12, 13, 14, 15]
    grid_values = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
    merged = merger(grid_values)

    assert merged.shape == (1, 4, 4)

    # Block (0, 0): top-left 2x2 -> [0, 1, 4, 5]
    assert torch.equal(merged[0, 0], torch.tensor([0.0, 1.0, 4.0, 5.0]))
    # Block (0, 1): top-right 2x2 -> [2, 3, 6, 7]
    assert torch.equal(merged[0, 1], torch.tensor([2.0, 3.0, 6.0, 7.0]))
    # Block (1, 0): bottom-left 2x2 -> [8, 9, 12, 13]
    assert torch.equal(merged[0, 2], torch.tensor([8.0, 9.0, 12.0, 13.0]))
    # Block (1, 1): bottom-right 2x2 -> [10, 11, 14, 15]
    assert torch.equal(merged[0, 3], torch.tensor([10.0, 11.0, 14.0, 15.0]))


def test_spatial_merge_invalid_inputs():
    """Verify merger rejects odd grid sizes or mismatched dimensions."""
    with pytest.raises(ValueError):
        SpatialMerge2x2(grid_size=23, vision_dim=768)

    merger = SpatialMerge2x2(grid_size=24, vision_dim=768)
    with pytest.raises(ValueError):
        merger(torch.randn(2, 575, 768))  # Wrong patch count
