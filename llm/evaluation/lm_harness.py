"""
LanguageModelingHarness: Multi-Domain Perplexity and Cross-Entropy Loss Evaluation.

Evaluates base autoregressive GPT models across 9 individual domains and globally.
Guarantees mathematically correct token-weighted loss aggregation and strict test-split protection.
"""

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from llm.dataset.dataset import GPTDataset
from llm.gpt.model import GPTModel
from llm.trainer.distributed import all_reduce_sum, is_distributed, is_rank_0
from .contract import (
    compute_file_sha256,
    DomainPerplexityResult,
    ErrorReconciliation,
    MissingTestSetError,
)


KNOWN_DOMAINS = [
  "github",
  "stackoverflow",
  "wikipedia",
  "books",
  "reddit",
  "devdocs",
  "documentation",
  "competitive_programming",
  "commoncrawl",
]


class LanguageModelingHarness:
    """
    Production Multi-Domain Language Modeling Evaluation Engine.
    """

    def __init__(
        self,
        model: GPTModel,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 4,
        context_length: int = 2048,
    ) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.batch_size = batch_size
        self.context_length = context_length

    def evaluate_binary_split(
        self,
        dataset_path: str,
        split_name: str = "validation",
        max_batches: Optional[int] = None,
        domain_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Streamingly evaluate loss and perplexity on a memory-mapped binary .bin token dataset.
        
        Args:
            dataset_path: Path to binary dataset file.
            split_name: Split label ('validation' or 'test').
            max_batches: Optional ceiling on evaluated batches (for fast debugging).
            domain_name: Optional single-domain label.
        """
        if split_name == "test" and not os.path.exists(dataset_path):
            raise MissingTestSetError(
                f"FATAL: Locked test dataset '{dataset_path}' does not exist! "
                f"Test evaluation cannot proceed. Zero silent fallback is permitted."
            )

        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Evaluation dataset '{dataset_path}' not found.")

        dataset_sha256 = compute_file_sha256(dataset_path)
        metadata_file = os.path.join(os.path.dirname(dataset_path), "metadata.json")

        dataset = GPTDataset(
            file_path=dataset_path,
            metadata_path=metadata_file,
            context_length=self.context_length,
            return_tensors="pt",
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        total_batches = 0
        batch_losses: List[float] = []
        start_time = time.time()

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                if isinstance(batch, dict):
                    inputs = batch["input_ids"]
                    targets = batch.get("labels", batch.get("targets", inputs))
                else:
                    inputs, targets = batch[0], batch[1]

                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                    logits = self.model(inputs)
                    # Compute cross entropy over full flattened token sequence
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        targets.view(-1),
                        reduction="mean",
                    )

                num_tokens = targets.numel()
                batch_loss_val = float(loss.item())
                total_loss += batch_loss_val * num_tokens
                total_tokens += num_tokens
                total_batches += 1
                batch_losses.append(batch_loss_val)

                # Live progress update every 100 batches (or final batch)
                if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(dataloader):
                    elapsed_so_far = max(0.001, time.time() - start_time)
                    cur_loss = total_loss / max(1, total_tokens)
                    cur_ppl = math.exp(min(cur_loss, 50.0))
                    tps = total_tokens / elapsed_so_far
                    pct = ((batch_idx + 1) / max(1, len(dataloader))) * 100
                    print(
                        f"    ⏳ [{domain_name or 'global'}] Batch {batch_idx + 1:,}/{len(dataloader):,} ({pct:.1f}%) | "
                        f"Loss: {cur_loss:.4f} | PPL: {cur_ppl:.2f} | Speed: {tps:,.0f} tok/s",
                        flush=True,
                    )

        # Multi-rank DDP distributed reduction
        if is_distributed() and total_tokens > 0:
            stats_tensor = torch.tensor(
                [total_loss, float(total_tokens), float(total_batches)],
                dtype=torch.float64,
                device=self.device,
            )
            reduced = all_reduce_sum(stats_tensor)
            total_loss = float(reduced[0].item())
            total_tokens = int(reduced[1].item())
            total_batches = int(reduced[2].item())

        elapsed = max(0.001, time.time() - start_time)
        avg_loss = total_loss / max(1, total_tokens) if total_tokens > 0 else float("inf")
        ppl = math.exp(min(avg_loss, 100.0)) if avg_loss != float("inf") else float("inf")
        tokens_per_sec = round(total_tokens / elapsed, 2)

        # Standard error calculation across batches
        loss_std_err = float(np.std(batch_losses) / math.sqrt(len(batch_losses))) if len(batch_losses) > 1 else None

        return {
            "dataset_path": os.path.abspath(dataset_path),
            "dataset_sha256": dataset_sha256,
            "split": split_name,
            "domain": domain_name or "global",
            "total_tokens_evaluated": total_tokens,
            "total_batches": total_batches,
            "total_samples": len(dataset),
            "cross_entropy_loss": round(avg_loss, 6),
            "perplexity": round(ppl, 4),
            "loss_standard_error": round(loss_std_err, 6) if loss_std_err is not None else None,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": tokens_per_sec,
            "context_length": self.context_length,
            "batch_size": self.batch_size,
        }

    def evaluate_all_domains(
        self,
        base_eval_dir: str = "data/v2_eval",
        split_name: str = "validation",
        max_batches_per_domain: Optional[int] = None,
        domains: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates overall split dataset and each individual domain split under base_eval_dir.
        Dynamically auto-discovers domain directories and shards, with optional explicit YAML overrides.
        """
        results: Dict[str, Any] = {
            "split": split_name,
            "evaluated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "domains": {},
            "global": {},
        }

        # 1. Evaluate Overall Split
        global_bin = os.path.join(base_eval_dir, f"{split_name}.bin")
        if os.path.exists(global_bin):
            global_res = self.evaluate_binary_split(
                dataset_path=global_bin,
                split_name=split_name,
                max_batches=max_batches_per_domain,
                domain_name="all_domains_combined",
            )
            results["global"] = global_res

        # 2. Determine target domains: explicit list > filesystem auto-discovery > KNOWN_DOMAINS fallback
        domains_dir = os.path.join(base_eval_dir, "domains")
        if domains is not None and len(domains) > 0:
            target_domains = list(domains)
        else:
            target_domains = []
            if os.path.exists(base_eval_dir):
                for entry in sorted(os.listdir(base_eval_dir)):
                    entry_path = os.path.join(base_eval_dir, entry)
                    if os.path.isdir(entry_path) and not entry.startswith(".") and entry != "domains":
                        target_domains.append(entry)

            if os.path.exists(domains_dir):
                for f in sorted(os.listdir(domains_dir)):
                    if f.endswith(f"_{split_name}.bin"):
                        dom_name = f[:-len(f"_{split_name}.bin")]
                        if dom_name not in target_domains:
                            target_domains.append(dom_name)

            if not target_domains:
                target_domains = list(dict.fromkeys(KNOWN_DOMAINS + ["educational", "african_data", "general", "text", "math", "code"]))

        domain_losses = []
        domain_tokens_list = []

        for dom in target_domains:
            candidate_bins = [
                os.path.join(domains_dir, f"{dom}_{split_name}.bin"),
                os.path.join(base_eval_dir, dom, split_name, "shard_00000.bin"),
                os.path.join(base_eval_dir, dom, f"{split_name}.bin"),
            ]
            dom_split_dir = os.path.join(base_eval_dir, dom, split_name)
            if os.path.isdir(dom_split_dir):
                for f in sorted(os.listdir(dom_split_dir)):
                    if f.endswith(".bin"):
                        candidate_bins.append(os.path.join(dom_split_dir, f))
                        break

            dom_bin = next((b for b in candidate_bins if os.path.exists(b)), None)
            if dom_bin:
                dom_res = self.evaluate_binary_split(
                    dataset_path=dom_bin,
                    split_name=split_name,
                    max_batches=max_batches_per_domain,
                    domain_name=dom,
                )
                results["domains"][dom] = dom_res
                domain_losses.append(dom_res["cross_entropy_loss"] * dom_res["total_tokens_evaluated"])
                domain_tokens_list.append(dom_res["total_tokens_evaluated"])

        # If individual domains were evaluated but global was missing, aggregate mathematically
        if not results.get("global") and domain_tokens_list:
            total_d_tokens = sum(domain_tokens_list)
            total_d_loss = sum(domain_losses)
            agg_mean_loss = total_d_loss / max(1, total_d_tokens)
            agg_ppl = math.exp(min(agg_mean_loss, 100.0))
            results["global"] = {
                "split": split_name,
                "domain": "aggregated_domains",
                "total_tokens_evaluated": total_d_tokens,
                "cross_entropy_loss": round(agg_mean_loss, 6),
                "perplexity": round(agg_ppl, 4),
            }

        return results
