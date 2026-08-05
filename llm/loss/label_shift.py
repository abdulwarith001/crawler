"""
LabelShifter module performing auto-regressive next-token label alignment.
"""

from typing import Tuple
import torch
from .exceptions import InvalidLossError, LabelShiftError


class LabelShifter:
    """
    Utility module for auto-regressive next-token prediction label alignment.
    
    Given:
        Input Tokens:   [ A, B, C, D ]
        Predicted Logits at positions: [ L_A, L_B, L_C, L_D ]
        Target Tokens:  [ B, C, D, EOS ]
        
    Next-token auto-regressive alignment drops the last logit L_D (since there is no token after D)
    and drops the first target token A (since position 0 predicts B):
        Shifted Logits:  [ L_A, L_B, L_C ]  Shape: (B, L-1, V)
        Shifted Targets: [  B,   C,   D  ]  Shape: (B, L-1)
    """

    @staticmethod
    def shift(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Shift logits and target token IDs for next-token prediction.
        
        Args:
            logits: 3D float tensor of shape (batch_size, sequence_length, vocab_size).
            targets: 2D integer tensor of shape (batch_size, sequence_length).
            
        Returns:
            Tuple of (shift_logits, shift_targets) of shapes (B, L-1, V) and (B, L-1).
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

        batch_size, seq_len, vocab_size = logits.shape
        target_b, target_l = targets.shape

        if batch_size != target_b or seq_len != target_l:
            raise LabelShiftError(
                f"Shape mismatch between logits (B={batch_size}, L={seq_len}) "
                f"and targets (B={target_b}, L={target_l})"
            )

        if seq_len < 2:
            raise LabelShiftError(
                f"Sequence length L must be >= 2 to perform next-token label shifting, got {seq_len}"
            )

        # Shift logits: drop last position L-1 -> (B, L-1, V)
        shift_logits = logits[:, :-1, :].contiguous()

        # Shift targets: drop first position 0 -> (B, L-1)
        shift_targets = targets[:, 1:].contiguous()

        return shift_logits, shift_targets
