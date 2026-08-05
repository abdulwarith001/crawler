"""
Batch container module representing a single training batch of tensors.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import torch

from .exceptions import BatchError


@dataclass
class Batch:
    """
    Production Batch container representing one training mini-batch.
    
    Resembles HuggingFace BatchEncoding and PyTorch Lightning Batch containers.
    
    Fields:
        input_ids: Torch Tensor of shape (B, L) containing input token sequence IDs.
        labels: Torch Tensor of shape (B, L) containing auto-regressive shifted target IDs.
        attention_mask: Optional Torch Tensor of shape (B, L) mask (1 for valid, 0 for padded).
        metadata: Optional dictionary of batch metadata (e.g. step, worker_id).
    """
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    metadata: Optional[Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate tensor shapes and dimensions."""
        if not isinstance(self.input_ids, torch.Tensor):
            raise BatchError("input_ids must be a torch.Tensor")
        if not isinstance(self.labels, torch.Tensor):
            raise BatchError("labels must be a torch.Tensor")

        if self.input_ids.dim() != 2:
            raise BatchError(f"input_ids must be 2D tensor (B, L), got shape {tuple(self.input_ids.shape)}")
        if self.labels.dim() != 2:
            raise BatchError(f"labels must be 2D tensor (B, L), got shape {tuple(self.labels.shape)}")

        if self.input_ids.shape != self.labels.shape:
            raise BatchError(
                f"Shape mismatch: input_ids shape {tuple(self.input_ids.shape)} != labels shape {tuple(self.labels.shape)}"
            )

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (batch_size, sequence_length) tuple."""
        return tuple(self.input_ids.shape)

    @property
    def batch_size(self) -> int:
        """Return batch size B (first dimension)."""
        return self.input_ids.size(0)

    @property
    def sequence_length(self) -> int:
        """Return sequence length L (second dimension)."""
        return self.input_ids.size(1)

    @property
    def device(self) -> torch.device:
        """Return current PyTorch device of the batch tensors."""
        return self.input_ids.device

    @property
    def dtype(self) -> torch.dtype:
        """Return data type of input_ids tensor."""
        return self.input_ids.dtype

    def to(self, device: Union[str, torch.device], non_blocking: bool = False) -> "Batch":
        """
        Transfer all batch tensors to destination device (e.g. 'mps', 'cuda', 'cpu').
        
        Args:
            device: Destination torch.device or device string ('mps', 'cuda', 'cpu').
            non_blocking: Whether to perform asynchronous non-blocking host-to-device copy.
            
        Returns:
            New Batch instance with tensors on target device.
        """
        target_device = torch.device(device) if isinstance(device, str) else device

        new_input_ids = self.input_ids.to(device=target_device, non_blocking=non_blocking)
        new_labels = self.labels.to(device=target_device, non_blocking=non_blocking)
        
        new_attn_mask = (
            self.attention_mask.to(device=target_device, non_blocking=non_blocking)
            if self.attention_mask is not None
            else None
        )

        return Batch(
            input_ids=new_input_ids,
            labels=new_labels,
            attention_mask=new_attn_mask,
            metadata=self.metadata,
        )

    def cpu(self) -> "Batch":
        """Convenience shortcut to transfer batch tensors to CPU."""
        return self.to("cpu")

    def pin_memory(self) -> "Batch":
        """
        Pin memory of batch tensors in host RAM for faster GPU transfer.
        """
        pinned_input_ids = self.input_ids.pin_memory()
        pinned_labels = self.labels.pin_memory()
        pinned_attn_mask = (
            self.attention_mask.pin_memory() if self.attention_mask is not None else None
        )
        return Batch(
            input_ids=pinned_input_ids,
            labels=pinned_labels,
            attention_mask=pinned_attn_mask,
            metadata=self.metadata,
        )

    def numpy(self) -> Dict[str, np.ndarray]:
        """Convert batch tensors to NumPy arrays."""
        res = {
            "input_ids": self.input_ids.detach().cpu().numpy(),
            "labels": self.labels.detach().cpu().numpy(),
        }
        if self.attention_mask is not None:
            res["attention_mask"] = self.attention_mask.detach().cpu().numpy()
        return res

    def __len__(self) -> int:
        """Return batch size B."""
        return self.batch_size

    def __getitem__(self, key: str) -> torch.Tensor:
        """Dictionary-style tensor access (e.g. batch['input_ids'])."""
        if key == "input_ids":
            return self.input_ids
        elif key == "labels":
            return self.labels
        elif key == "attention_mask":
            if self.attention_mask is None:
                raise KeyError(f"Key '{key}' requested but attention_mask is None")
            return self.attention_mask
        else:
            raise KeyError(f"Unknown key '{key}'. Valid keys are 'input_ids', 'labels', 'attention_mask'.")
