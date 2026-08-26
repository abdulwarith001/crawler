"""
ContextEvaluator: Evaluates language modeling performance across context lengths {128, 256, 512, 1024, 1536, 2048}.
"""

import math
import os
import time
from typing import Any, Dict, List, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from llm.dataset.dataset import GPTDataset
from llm.gpt.model import GPTModel


class ContextEvaluator:
    """
    Evaluates loss and perplexity scaling as context length increases.
    """

    CONTEXT_LENGTH_LADDER = [128, 256, 512, 1024, 1536, 2048]

    def __init__(
        self,
        model: GPTModel,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 4,
    ) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.batch_size = batch_size

    def evaluate_scaling(
        self,
        dataset_path: str,
        ladder: Optional[List[int]] = None,
        max_tokens_per_context: int = 500_000,
    ) -> Dict[str, Any]:
        """
        Evaluate perplexity across each context length in the ladder on a fixed token budget.
        """
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path '{dataset_path}' does not exist.")

        eval_ladder = ladder or [
            ctx for ctx in self.CONTEXT_LENGTH_LADDER
            if ctx <= self.model.model_config.context_length
        ]

        ladder_results: Dict[str, Any] = {}
        baseline_loss: Optional[float] = None

        self.model.eval()

        metadata_file = os.path.join(os.path.dirname(dataset_path), "metadata.json")
        for ctx_len in eval_ladder:
            dataset = GPTDataset(
                file_path=dataset_path,
                metadata_path=metadata_file,
                context_length=ctx_len,
                return_tensors="pt",
            )
            dataloader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(self.device.type == "cuda"),
            )

            max_batches = max(1, max_tokens_per_context // (self.batch_size * ctx_len))
            total_loss = 0.0
            total_tokens = 0
            start_t = time.time()

            with torch.no_grad():
                for batch_idx, batch in enumerate(dataloader):
                    if batch_idx >= max_batches:
                        break

                    inputs = batch["input_ids"].to(self.device, non_blocking=True)
                    targets = batch["labels"].to(self.device, non_blocking=True)

                    with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                        logits = self.model(inputs)
                        loss = F.cross_entropy(
                            logits.view(-1, logits.size(-1)),
                            targets.view(-1),
                            reduction="mean",
                        )

                    num_tokens = targets.numel()
                    total_loss += float(loss.item()) * num_tokens
                    total_tokens += num_tokens

            elapsed = max(0.001, time.time() - start_t)
            mean_loss = total_loss / max(1, total_tokens) if total_tokens > 0 else float("inf")
            ppl = math.exp(min(mean_loss, 100.0))

            if baseline_loss is None:
                baseline_loss = mean_loss

            degradation_pct = round(((mean_loss - baseline_loss) / max(1e-6, baseline_loss)) * 100, 2)

            ladder_results[str(ctx_len)] = {
                "context_length": ctx_len,
                "total_tokens_evaluated": total_tokens,
                "cross_entropy_loss": round(mean_loss, 4),
                "perplexity": round(ppl, 2),
                "degradation_vs_baseline_pct": degradation_pct,
                "tokens_per_second": round(total_tokens / elapsed, 1),
            }

        return {
            "model_max_context": self.model.model_config.context_length,
            "dataset_path": dataset_path,
            "ladder_results": ladder_results,
        }
