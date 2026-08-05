"""
Batch Collator module for stacking dataset samples into mini-batch Batch containers.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import torch

from .batch import Batch
from .exceptions import BatchError


class BatchCollator:
    """
    Production Batch Collator for PyTorch GPT DataLoader.
    
    Responsibilities:
    - Receives a list of sample dictionaries from GPTDataset.
    - Stacks individual 1D sample arrays/tensors into 2D mini-batch tensors (B, L).
    - Converts token IDs to torch.long (torch.int64) required by PyTorch loss functions.
    - Constructs and returns a structured Batch container.
    """

    def __init__(
        self,
        pad_token_id: Optional[int] = None,
        return_attention_mask: bool = False,
    ) -> None:
        """
        Initialize BatchCollator.
        
        Args:
            pad_token_id: Optional padding token ID for future variable length collation.
            return_attention_mask: Whether to generate attention mask tensors.
        """
        self.pad_token_id = pad_token_id
        self.return_attention_mask = return_attention_mask

    def __call__(self, samples: List[Dict[str, Any]]) -> Batch:
        """
        Collate a list of sample dictionaries into a single Batch container.
        
        Args:
            samples: List of sample dictionaries containing 'input_ids' and 'labels'.
            
        Returns:
            Batch container object with stacked input_ids and labels tensors of shape (B, L).
        """
        if not samples:
            raise BatchError("Cannot collate empty samples list")

        input_ids_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []

        for item in samples:
            if isinstance(item, dict):
                x = item["input_ids"]
                y = item["labels"]
            elif isinstance(item, (tuple, list)):
                x, y = item[0], item[1]
            else:
                raise BatchError(f"Unsupported sample type in collator: {type(item)}")

            # Convert NumPy arrays to PyTorch tensors if needed
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x)
            if isinstance(y, np.ndarray):
                y = torch.from_numpy(y)

            # Ensure torch.long (int64) data type
            if x.dtype != torch.long:
                x = x.to(torch.long)
            if y.dtype != torch.long:
                y = y.to(torch.long)

            input_ids_list.append(x)
            labels_list.append(y)

        # Stack 1D tensors of shape (L,) into 2D tensor of shape (B, L)
        batch_input_ids = torch.stack(input_ids_list, dim=0)
        batch_labels = torch.stack(labels_list, dim=0)

        # Generate attention mask if requested or if padding exists
        attention_mask: Optional[torch.Tensor] = None
        if self.return_attention_mask:
            if self.pad_token_id is not None:
                attention_mask = (batch_input_ids != self.pad_token_id).to(torch.long)
            else:
                attention_mask = torch.ones_like(batch_input_ids, dtype=torch.long)

        return Batch(
            input_ids=batch_input_ids,
            labels=batch_labels,
            attention_mask=attention_mask,
        )
