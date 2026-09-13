"""
Vision Encoder Module for Nylon Multimodal Architecture.

Wraps Vision Transformer backbones (e.g. Google SigLIP-Base patch-16 384x384),
standardizing input processing and feature extraction with parameter freezing guarantees.
"""

import os
from typing import Optional, Tuple
import torch
import torch.nn as nn


class VisionEncoderWrapper(nn.Module):
    """
    Standardized wrapper around a Vision Transformer (ViT) backbone.

    Default specifications:
        - Image Resolution: 384 x 384
        - Patch Size: 16 x 16
        - Spatial Grid: (384 / 16) x (384 / 16) = 24 x 24 = 576 patches
        - Output Feature Dimension: 768

    Supports:
        - Pretrained model loading: Google SigLIP (google/siglip-base-patch16-384)
          with automatic detection and downloading via Hugging Face.
        - Native ViT architecture for deterministic offline testing without network/disk dependencies.
        - Explicit freeze() method to lock parameters during training.
    """

    def __init__(
        self,
        image_size: int = 384,
        patch_size: int = 16,
        vision_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        model_name: Optional[str] = "google/siglip-base-patch16-384",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.vision_dim = vision_dim
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.model_name = model_name
        self.pretrained = pretrained
        self.backbone = None

        if pretrained and model_name:
            print(f"[VisionEncoder] Initializing pretrained vision backbone: {model_name}")
            try:
                from transformers import SiglipVisionModel
                self.backbone = SiglipVisionModel.from_pretrained(model_name)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load or download pretrained vision encoder '{model_name}': {e}. "
                    f"Please ensure you have network connectivity and sufficient disk space (~850 MB)."
                )
        else:
            # Native PyTorch Transformer backbone for deterministic offline testing
            self.patch_embed = nn.Conv2d(
                in_channels=3,
                out_channels=vision_dim,
                kernel_size=patch_size,
                stride=patch_size,
                bias=True,
            )
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, vision_dim))
            nn.init.normal_(self.pos_embed, std=0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=vision_dim,
                nhead=num_heads,
                dim_feedforward=vision_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.ln_post = nn.LayerNorm(vision_dim)

    def freeze(self) -> None:
        """Freeze all parameters in the vision encoder for alignment / instruction training."""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self) -> None:
        """Unfreeze parameters for full end-to-end multimodal training."""
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: Float tensor of shape (B, 3, H, W) normalized to [-1, 1] or [0, 1].

        Returns:
            Patch feature tensor of shape (B, 576, vision_dim).
        """
        b, c, h, w = pixel_values.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(f"Expected image resolution {self.image_size}x{self.image_size}, got {h}x{w}")

        if self.backbone is not None:
            outputs = self.backbone(pixel_values=pixel_values)
            return outputs.last_hidden_state

        # Native ViT execution
        x = self.patch_embed(pixel_values)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, vision_dim)
        x = x + self.pos_embed
        x = self.encoder(x)
        x = self.ln_post(x)
        return x
