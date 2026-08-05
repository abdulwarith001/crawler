"""
Evaluator module running validation loops in model.eval() evaluation mode.
"""

import math
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from llm.loss.cross_entropy import GPTCrossEntropyLoss


class Evaluator:
    """
    Evaluation engine calculating validation loss and perplexity without gradient autograd tracking.
    """

    @staticmethod
    def evaluate(
        model: nn.Module,
        dataloader: DataLoader,
        loss_fn: GPTCrossEntropyLoss,
        device: torch.device,
        max_batches: int = 50,
    ) -> Tuple[float, float]:
        """
        Run validation pass over evaluation dataloader.
        
        Args:
            model: PyTorch GPTModel instance.
            dataloader: Validation PyTorch DataLoader instance.
            loss_fn: GPTCrossEntropyLoss instance.
            device: Target execution device.
            max_batches: Maximum validation batches to evaluate (default: 50).
            
        Returns:
            Tuple of (average_eval_loss, eval_perplexity).
        """
        was_training = model.training
        model.eval()

        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_batches:
                    break

                if hasattr(batch, "input_ids") and (hasattr(batch, "labels") or hasattr(batch, "targets")):
                    input_ids = batch.input_ids.to(device)
                    targets = getattr(batch, "labels", getattr(batch, "targets", None)).to(device)
                elif isinstance(batch, (tuple, list)):
                    input_ids, targets = batch[0].to(device), batch[1].to(device)
                elif isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device)
                    targets = batch.get("targets", batch.get("labels", batch["input_ids"])).to(device)
                else:
                    input_ids = batch.to(device)
                    targets = input_ids.clone()

                logits = model(input_ids)
                loss = loss_fn(logits, targets)

                total_loss += float(loss.item())
                total_batches += 1

        if was_training:
            model.train()

        avg_loss = total_loss / max(1, total_batches)
        perplexity = math.exp(min(avg_loss, 20.0))

        return avg_loss, perplexity
