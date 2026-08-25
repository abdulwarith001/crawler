"""
Direct Preference Optimization (DPO) Loss Module.

Implements the Bradley-Terry preference loss for policy optimization
against a frozen reference model without an explicit reward model.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DPOLoss(nn.Module):
    """
    Direct Preference Optimization (DPO) Loss.
    
    Mathematical Formulation:
        L_DPO(theta; pi_ref) = -E_{(x, y_w, y_l)} [ log sigma( beta * (log(pi_theta(y_w|x)/pi_ref(y_w|x)) 
                                                                    - log(pi_theta(y_l|x)/pi_ref(y_l|x))) ) ]
    """

    def __init__(
        self,
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        length_normalization: bool = False,
    ) -> None:
        """
        Initialize DPOLoss.
        
        Args:
            beta: Temperature parameter scaling the implicit reward (default: 0.1).
            label_smoothing: Optional conservative label smoothing factor.
            length_normalization: Whether to normalize log-probs by sequence length.
        """
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.length_normalization = length_normalization

    @staticmethod
    def get_batch_logps(
        logits: torch.Tensor,
        labels: torch.Tensor,
        length_normalization: bool = False,
    ) -> torch.Tensor:
        """
        Compute sequence-level log probabilities from logits and labels with -100 masking.
        
        Args:
            logits: Output logits of shape [batch_size, seq_len, vocab_size].
            labels: Target labels of shape [batch_size, seq_len], with -100 on prompt & pad tokens.
            length_normalization: Whether to divide total log-prob by number of active tokens.
            
        Returns:
            Tensor of shape [batch_size] containing summed or averaged log probabilities.
        """
        if logits.shape[1] <= 1:
            raise ValueError(f"Sequence length must be > 1 to compute next-token logps, got {logits.shape[1]}")

        # Shift logits and labels for autoregressive next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()  # [B, T-1, V]
        shift_labels = labels[:, 1:].contiguous()      # [B, T-1]

        # Compute log softmax across vocabulary
        log_probs = F.log_softmax(shift_logits, dim=-1)  # [B, T-1, V]

        # Mask of valid tokens (ignore -100 prompt/pad positions)
        loss_mask = (shift_labels != -100).float()       # [B, T-1]

        # Replace -100 with 0 temporarily for gather indexing safety
        safe_labels = shift_labels.clone()
        safe_labels[shift_labels == -100] = 0

        # Gather per-token log-probabilities of target tokens
        per_token_logps = log_probs.gather(
            dim=-1,
            index=safe_labels.unsqueeze(-1)
        ).squeeze(-1)                                    # [B, T-1]

        # Apply mask to zero-out prompt and padding tokens
        per_token_logps = per_token_logps * loss_mask

        if length_normalization:
            response_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)
            return per_token_logps.sum(dim=-1) / response_lengths
        else:
            return per_token_logps.sum(dim=-1)

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Calculate DPO loss and telemetry metrics.
        
        Args:
            policy_chosen_logps: Log-probs of chosen response under policy pi_theta [B].
            policy_rejected_logps: Log-probs of rejected response under policy pi_theta [B].
            reference_chosen_logps: Log-probs of chosen response under reference pi_ref [B].
            reference_rejected_logps: Log-probs of rejected response under reference pi_ref [B].
            
        Returns:
            Tuple of (loss_tensor, metrics_dict).
        """
        # 1. Compute log ratios
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps

        logits = pi_logratios - ref_logratios  # [B]

        # 2. Bradley-Terry loss with optional label smoothing
        if self.label_smoothing > 0.0:
            losses = (
                -F.logsigmoid(self.beta * logits) * (1.0 - self.label_smoothing)
                - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )
        else:
            losses = -F.logsigmoid(self.beta * logits)

        loss = losses.mean()

        # 3. Compute telemetry & reward metrics (detached from autograd graph)
        with torch.no_grad():
            chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps)
            rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps)
            reward_margins = chosen_rewards - rejected_rewards
            accuracy = (chosen_rewards > rejected_rewards).float().mean()

            chosen_logprob_drift = (policy_chosen_logps - reference_chosen_logps).mean()
            rejected_logprob_drift = (policy_rejected_logps - reference_rejected_logps).mean()

            # Approximate token-level KL divergence telemetry
            approx_kl = 0.5 * ((policy_chosen_logps - reference_chosen_logps) ** 2).mean()

        metrics = {
            "loss": loss.detach(),
            "chosen_reward": chosen_rewards.mean(),
            "rejected_reward": rejected_rewards.mean(),
            "reward_margin": reward_margins.mean(),
            "accuracy": accuracy,
            "chosen_logprob_drift": chosen_logprob_drift,
            "rejected_logprob_drift": rejected_logprob_drift,
            "approx_kl": approx_kl,
        }

        return loss, metrics
