"""
Unified loss engine combining Policy Gradient (REINFORCE/PPO), Sampled KL regularization, and LM retention loss.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import RLAlgorithm, RLAlgorithmOutput
from .reinforce import REINFORCEAlgorithm
from .ppo import PPOAlgorithm
from .kl import SampledKLEstimator
from llm.gpt.model import GPTModel


@dataclass
class VRRLLossOutput:
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    lm_loss: torch.Tensor
    metrics: Dict[str, float] = field(default_factory=dict)


class VRRLLoss(nn.Module):
    """
    Unified loss orchestrator:
    L_total = L_RL + kl_weight * L_KL + lm_weight * L_LM
    """

    def __init__(
        self,
        algorithm: RLAlgorithm,
        kl_estimator: Optional[SampledKLEstimator] = None,
        kl_weight: float = 0.0,
        lm_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.algorithm = algorithm
        self.kl_estimator = kl_estimator
        self.kl_weight = kl_weight
        self.lm_weight = lm_weight

    def forward(
        self,
        summed_logprobs: torch.Tensor,
        rewards: torch.Tensor,
        entropy: Optional[torch.Tensor] = None,
        old_logprobs: Optional[torch.Tensor] = None,
        token_logprobs: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        retention_batch: Optional[Dict[str, torch.Tensor]] = None,
        policy_model: Optional[GPTModel] = None,
    ) -> VRRLLossOutput:
        device = summed_logprobs.device

        # 1. Base RL Policy Loss (REINFORCE or PPO)
        rl_out = self.algorithm.compute_loss(
            summed_logprobs=summed_logprobs,
            rewards=rewards,
            entropy=entropy,
            old_logprobs=old_logprobs,
            token_logprobs=token_logprobs,
            action_mask=action_mask,
        )
        policy_loss = rl_out.policy_loss
        total_loss = rl_out.total_loss

        # 2. Sampled KL Regularization
        kl_loss = torch.tensor(0.0, device=device)
        kl_val = 0.0
        if self.kl_weight > 0.0 and self.kl_estimator is not None and token_logprobs is not None and input_ids is not None and action_mask is not None:
            kl_loss, kl_val = self.kl_estimator.compute_sampled_kl(
                policy_token_logprobs=token_logprobs,
                input_ids=input_ids,
                action_mask=action_mask,
            )
            total_loss = total_loss + self.kl_weight * kl_loss

        # 3. LM Retention Loss (Standard next-token cross entropy on replay text)
        lm_loss = torch.tensor(0.0, device=device)
        lm_val = 0.0
        if self.lm_weight > 0.0 and retention_batch is not None and policy_model is not None:
            ret_input = retention_batch["input_ids"].to(device)
            ret_labels = retention_batch.get("labels", ret_input).to(device)
            ret_logits = policy_model(ret_input)
            
            shift_logits = ret_logits[:, :-1, :].contiguous().view(-1, ret_logits.size(-1))
            shift_labels = ret_labels[:, 1:].contiguous().view(-1)
            lm_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            lm_val = lm_loss.item()
            total_loss = total_loss + self.lm_weight * lm_loss

        metrics = dict(rl_out.metrics)
        metrics.update({
            "total_loss": total_loss.item(),
            "kl_loss": kl_val,
            "lm_loss": lm_val,
        })

        return VRRLLossOutput(
            total_loss=total_loss,
            policy_loss=policy_loss,
            kl_loss=kl_loss,
            lm_loss=lm_loss,
            metrics=metrics,
        )
