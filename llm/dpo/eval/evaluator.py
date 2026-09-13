"""
DPO Validation & Benchmark Evaluator.
"""

from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from llm.dpo.loss.dpo_loss import DPOLoss
from llm.dpo.eval.metrics import DPOMetricsTracker


class DPOEvaluator:
    """
    Evaluates policy models against reference models on preference datasets.
    """

    @staticmethod
    def evaluate(
        policy_model: nn.Module,
        reference_model: nn.Module,
        dataloader: DataLoader,
        loss_fn: DPOLoss,
        device: torch.device,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, float]:
        policy_model.eval()
        reference_model.eval()

        total_loss = 0.0
        total_acc = 0.0
        total_margin = 0.0
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0
        num_batches = 0
        domain_metrics: Dict[str, Dict[str, List[float]]] = {}

        with torch.no_grad():
            for batch in dataloader:
                chosen_input_ids = batch["chosen_input_ids"].to(device)
                chosen_labels = batch["chosen_labels"].to(device)
                rejected_input_ids = batch["rejected_input_ids"].to(device)
                rejected_labels = batch["rejected_labels"].to(device)
                batch_size = chosen_input_ids.shape[0]

                concatenated_inputs = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
                concatenated_labels = torch.cat([chosen_labels, rejected_labels], dim=0)

                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                    policy_logits = policy_model(concatenated_inputs)
                    policy_logps = DPOLoss.get_batch_logps(policy_logits, concatenated_labels)
                    policy_chosen_logps = policy_logps[:batch_size]
                    policy_rejected_logps = policy_logps[batch_size:]

                    ref_logits = reference_model(concatenated_inputs)
                    ref_logps = DPOLoss.get_batch_logps(ref_logits, concatenated_labels)
                    ref_chosen_logps = ref_logps[:batch_size]
                    ref_rejected_logps = ref_logps[batch_size:]

                loss, metrics = loss_fn(
                    policy_chosen_logps, policy_rejected_logps,
                    ref_chosen_logps, ref_rejected_logps,
                )

                total_loss += loss.item()
                total_acc += metrics["accuracy"].item()
                total_margin += metrics["reward_margin"].item()
                total_chosen_reward += metrics["chosen_reward"].item()
                total_rejected_reward += metrics["rejected_reward"].item()
                num_batches += 1

                # Track per-domain telemetry (separating identity from safety)
                if "domains" in batch:
                    domains = batch["domains"]
                    chosen_rewards = loss_fn.beta * (policy_chosen_logps - ref_chosen_logps)
                    rejected_rewards = loss_fn.beta * (policy_rejected_logps - ref_rejected_logps)
                    margins = (chosen_rewards - rejected_rewards).detach().cpu().tolist()
                    accs = (chosen_rewards > rejected_rewards).float().detach().cpu().tolist()

                    for dom, acc, marg in zip(domains, accs, margins):
                        if dom not in domain_metrics:
                            domain_metrics[dom] = {"accuracy": [], "margin": []}
                        domain_metrics[dom]["accuracy"].append(acc)
                        domain_metrics[dom]["margin"].append(marg)

        if num_batches == 0:
            return {}

        results = {
            "eval_dpo_loss": round(total_loss / num_batches, 4),
            "eval_accuracy": round(total_acc / num_batches, 4),
            "eval_reward_margin": round(total_margin / num_batches, 4),
            "eval_chosen_reward": round(total_chosen_reward / num_batches, 4),
            "eval_rejected_reward": round(total_rejected_reward / num_batches, 4),
        }

        for dom, stats in domain_metrics.items():
            if stats["accuracy"]:
                results[f"eval_{dom}_accuracy"] = round(sum(stats["accuracy"]) / len(stats["accuracy"]), 4)
                results[f"eval_{dom}_margin"] = round(sum(stats["margin"]) / len(stats["margin"]), 4)

        return results
