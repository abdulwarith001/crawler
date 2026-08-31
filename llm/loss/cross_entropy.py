"""
GPTCrossEntropyLoss module computing next-token prediction loss for custom GPT models.
"""

from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.config.model_config import ModelConfig
from .config import LossConfig
from .exceptions import InvalidLossError
from .label_shift import LabelShifter


class GPTCrossEntropyLoss(nn.Module):
    """
    Production Cross Entropy Loss layer for custom GPT models.
    
    Pipeline:
        Logits (B, L, V) & Targets (B, L)
        ↓
        Optional LabelShifter: shift_logits (B, L-1, V) & shift_targets (B, L-1)
        ↓
        Flattening: flat_logits (B*(L-1), V) & flat_targets (B*(L-1))
        ↓
        F.cross_entropy(flat_logits, flat_targets, ignore_index=-100, label_smoothing=ls)
        ↓
        Scalar Loss Tensor
    """

    def __init__(
        self,
        config: Union[ModelConfig, LossConfig, None] = None,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        shift_labels: bool = False,
        z_loss_weight: float = 0.0,
    ) -> None:
        """
        Initialize GPTCrossEntropyLoss module.
        
        Args:
            config: Optional ModelConfig or LossConfig instance.
            ignore_index: Target token ID to ignore during loss computation (default: -100).
            label_smoothing: Label smoothing factor in [0.0, 1.0) (default: 0.0).
            reduction: Loss reduction mode ('mean', 'sum', 'none') (default: 'mean').
            shift_labels: Whether to perform auto-regressive label shifting (default: False).
            z_loss_weight: Auxiliary logit regularization factor log^2(sum(exp(logits))) (default: 0.0).
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = LossConfig.from_model_config(config)
            self.config.ignore_index = ignore_index
            self.config.label_smoothing = label_smoothing
            self.config.reduction = reduction
            self.config.shift_labels = shift_labels
            self.config.z_loss_weight = z_loss_weight
        elif isinstance(config, LossConfig):
            self.config = config
        else:
            self.config = LossConfig(
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                reduction=reduction,
                shift_labels=shift_labels,
                z_loss_weight=z_loss_weight,
            )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass computing cross entropy loss (with optional Z-loss regularization).
        
        Args:
            logits: Unnormalized vocabulary logits of shape (batch_size, sequence_length, vocab_size).
            targets: Target token ID tensor of shape (batch_size, sequence_length).
            
        Returns:
            Computed scalar loss tensor (or unreduced loss tensor if reduction='none').
        """
        if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise InvalidLossError("Both logits and targets must be PyTorch torch.Tensor instances")

        if logits.dim() != 3:
            raise InvalidLossError(
                f"Logits must be a 3D tensor (batch_size, sequence_length, vocab_size), got shape {tuple(logits.shape)}"
            )

        if targets.dim() != 2:
            raise InvalidLossError(
                f"Targets must be a 2D tensor (batch_size, sequence_length), got shape {tuple(targets.shape)}"
            )

        # 1. Next-Token Auto-Regressive Label Shifting if enabled
        if self.config.shift_labels:
            shift_logits, shift_targets = LabelShifter.shift(logits, targets)
        else:
            shift_logits, shift_targets = logits, targets

        vocab_size = shift_logits.shape[-1]

        # 2. Reshape & Flatten: (B, L-1, V) -> (B * (L-1), V) and (B, L-1) -> (B * (L-1))
        flat_logits = shift_logits.view(-1, vocab_size)
        flat_targets = shift_targets.view(-1)

        # Check if all targets are ignored (-100) to prevent PyTorch cross_entropy NaN
        unmasked_mask = (flat_targets != self.config.ignore_index)
        if not unmasked_mask.any():
            return (flat_logits * 0.0).sum()

        # 3. PyTorch F.cross_entropy calculation
        ce_loss = F.cross_entropy(
            input=flat_logits,
            target=flat_targets,
            ignore_index=self.config.ignore_index,
            label_smoothing=self.config.label_smoothing,
            reduction=self.config.reduction,
        )

        # 4. Optional Z-Loss logit drift regularization: z_loss = weight * mean(log(sum(exp(z)))^2)
        if self.config.z_loss_weight > 0.0 and unmasked_mask.any():
            active_logits = flat_logits[unmasked_mask]
            log_z = torch.logsumexp(active_logits, dim=-1)
            z_loss = self.config.z_loss_weight * torch.mean(log_z ** 2)
            return ce_loss + z_loss

        return ce_loss
