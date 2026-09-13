"""
Multimodal Vision Projector with 2D Spatial Merging for Nylon.

Implements:
1. SpatialMerge2x2: Deterministic row-major 2x2 patch aggregation (576 patches -> 144 visual tokens).
2. VisionProjector: 2-layer MLP projection mapping aggregated visual features (3072-dim)
   into the Nylon LLM hidden dimension (2048-dim), totaling exactly 10,489,856 parameters (~10.5M).
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn


class SpatialMerge2x2(nn.Module):
    """
    Downsamples a 2D spatial grid of patch tokens by a factor of 2x2.

    Input: [B, H_patches * W_patches, vision_dim] (e.g., [B, 24*24=576, 768])
    Output: [B, (H/2) * (W/2), 4 * vision_dim] (e.g., [B, 12*12=144, 3072])

    Mathematical Invariant:
    The pooling follows deterministic row-major order:
        (y=0, x=0) -> (y=0, x=1) -> ... -> (y=11, x=11)
    """

    def __init__(self, grid_size: int = 24, vision_dim: int = 768) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.vision_dim = vision_dim
        if grid_size % 2 != 0:
            raise ValueError(f"grid_size must be even for 2x2 merging, got {grid_size}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, S, vision_dim) where S = grid_size * grid_size.

        Returns:
            Merged tensor of shape (B, (grid_size // 2) ** 2, 4 * vision_dim).
        """
        b, s, d = x.shape
        expected_s = self.grid_size * self.grid_size
        if s != expected_s:
            raise ValueError(f"Expected sequence length {expected_s} for grid {self.grid_size}x{self.grid_size}, got {s}")
        if d != self.vision_dim:
            raise ValueError(f"Expected vision_dim {self.vision_dim}, got {d}")

        h = w = self.grid_size
        # Reshape to 2D grid: (B, H, W, D)
        x_2d = x.view(b, h, w, d)

        # Decompose into 2x2 blocks: (B, H/2, 2, W/2, 2, D)
        h_half, w_half = h // 2, w // 2
        x_blocks = x_2d.view(b, h_half, 2, w_half, 2, d)

        # Permute to bring the 2x2 block dimensions together: (B, H/2, W/2, 2, 2, D)
        # and flatten the 2x2xD features into a single 4*D vector per merged position
        x_permuted = x_blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        x_merged = x_permuted.view(b, h_half * w_half, 4 * d)

        return x_merged


class VisionProjector(nn.Module):
    """
    Multimodal Projector connecting the vision encoder output to the Nylon LLM backbone.

    Pipeline:
        Raw patches [B, 576, 768]
        ↓
        SpatialMerge2x2
        ↓
        Merged tokens [B, 144, 3072]
        ↓
        Linear(3072, 2048) + GELU + Linear(2048, 2048)
        ↓
        Nylon visual tokens [B, 144, 2048]

    Parameter Count Verification:
        Layer 1: 3072 * 2048 + 2048 = 6,293,504
        Layer 2: 2048 * 2048 + 2048 = 4,196,352
        Total: 10,489,856 (~10.49M parameters)
    """

    def __init__(
        self,
        grid_size: int = 24,
        vision_dim: int = 768,
        llm_dim: int = 2048,
        use_spatial_merge: bool = True,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.use_spatial_merge = use_spatial_merge

        if use_spatial_merge:
            self.merger = SpatialMerge2x2(grid_size=grid_size, vision_dim=vision_dim)
            in_dim = 4 * vision_dim
        else:
            self.merger = None
            in_dim = vision_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, llm_dim, bias=True),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim, bias=True),
        )

        # Initialize projection weights with truncated normal / fan-in scaling
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def num_parameters(self) -> int:
        """Total trainable parameters in the projector."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_features: Tensor of shape (B, num_patches, vision_dim) e.g., (B, 576, 768).

        Returns:
            Projected visual tokens of shape (B, num_visual_tokens, llm_dim) e.g., (B, 144, 2048).
        """
        if self.use_spatial_merge and self.merger is not None:
            x = self.merger(visual_features)
        else:
            x = visual_features

        projected = self.mlp(x)
        return projected
