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
        total_tokens = 0
        total_batches = 0

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_batches:
                    break

                attn_mask = None
                if hasattr(batch, "input_ids") and (hasattr(batch, "labels") or hasattr(batch, "targets")):
                    input_ids = batch.input_ids.to(device)
                    targets = getattr(batch, "labels", getattr(batch, "targets", None)).to(device)
                    if getattr(batch, "attention_mask", None) is not None:
                        attn_mask = batch.attention_mask.to(device)
                elif isinstance(batch, (tuple, list)):
                    input_ids, targets = batch[0].to(device), batch[1].to(device)
                    if len(batch) > 2 and isinstance(batch[2], torch.Tensor):
                        attn_mask = batch[2].to(device)
                elif isinstance(batch, dict):
                    input_ids = batch["input_ids"].to(device)
                    targets = batch.get("targets", batch.get("labels", batch["input_ids"])).to(device)
                    if batch.get("attention_mask") is not None:
                        attn_mask = batch["attention_mask"].to(device)
                else:
                    input_ids = batch.to(device)
                    targets = input_ids.clone()

                model_mask = None
                if attn_mask is not None:
                    if attn_mask.dim() == 4:
                        model_mask = attn_mask.to(torch.bool)
                    elif (attn_mask == 0).any():
                        seq_len = input_ids.shape[1]
                        causal_2d = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
                        model_mask = causal_2d.unsqueeze(0).unsqueeze(0) & (attn_mask != 0).unsqueeze(1).unsqueeze(2)

                logits = model(input_ids, mask=model_mask)
                loss = loss_fn(logits, targets)

                num_tokens = targets.numel()
                total_loss += float(loss.item()) * num_tokens
                total_tokens += num_tokens
                total_batches += 1

        # Distributed all-reduce for exact global validation loss
        from llm.trainer.distributed import all_reduce_sum, is_distributed
        if is_distributed() and total_tokens > 0:
            loss_tensor = torch.tensor([total_loss, total_tokens, total_batches], dtype=torch.float64, device=device)
            reduced = all_reduce_sum(loss_tensor)
            total_loss = float(reduced[0].item())
            total_tokens = int(reduced[1].item())
            total_batches = int(reduced[2].item())

        avg_loss = total_loss / max(1, total_tokens) if total_tokens > 0 else float("inf")
        ppl = math.exp(min(avg_loss, 100.0)) if avg_loss != float("inf") else float("inf")

        if was_training:
            model.train()

        return round(avg_loss, 4), round(ppl, 2)
