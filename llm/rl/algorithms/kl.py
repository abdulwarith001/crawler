"""
Sampled KL Estimator against a frozen reference model.
"""

from typing import Optional, Tuple
import torch
import torch.nn.functional as F
from llm.gpt.model import GPTModel


class SampledKLEstimator:
    """
    Computes sampled KL divergence:
    D_hat_KL = (1 / |A|) * sum_{t in A} (log pi_theta(a_t | s_t) - log pi_ref(a_t | s_t))
    Ensures the reference model is strictly frozen and evaluated under torch.no_grad().
    """

    def __init__(self, reference_model: Optional[GPTModel] = None) -> None:
        self.reference_model = reference_model
        if self.reference_model is not None:
            self.reference_model.eval()
            for param in self.reference_model.parameters():
                param.requires_grad = False

    def compute_sampled_kl(
        self,
        policy_token_logprobs: torch.Tensor,  # (B, T-1)
        input_ids: torch.Tensor,              # (B, T)
        action_mask: torch.Tensor,            # (B, T)
    ) -> Tuple[torch.Tensor, float]:
        """
        Computes sampled KL divergence tensor and scalar metric.
        
        Args:
            policy_token_logprobs: (B, T-1) differentiable token logprobs from trainable policy.
            input_ids: (B, T) sequence of token IDs.
            action_mask: (B, T) binary mask for trainable action tokens.
            
        Returns:
            kl_loss: scalar differentiable tensor.
            kl_metric: float value for logging.
        """
        if self.reference_model is None:
            device = policy_token_logprobs.device
            return torch.tensor(0.0, device=device), 0.0

        shift_mask = action_mask[:, 1:].contiguous().to(policy_token_logprobs.dtype)
        shift_labels = input_ids[:, 1:].contiguous()

        with torch.no_grad():
            ref_logits = self.reference_model(input_ids)  # (B, T, V)
            ref_shift_logits = ref_logits[:, :-1, :].contiguous()
            ref_log_probs = F.log_softmax(ref_shift_logits, dim=-1)
            ref_token_logprobs = torch.gather(ref_log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

        # Difference in log-probabilities on action tokens
        # KL(pi || ref) ~ E_{a ~ pi} [log pi(a) - log ref(a)]
        token_kl = policy_token_logprobs - ref_token_logprobs
        masked_kl = token_kl * shift_mask

        denom = shift_mask.sum().clamp(min=1.0)
        kl_loss = masked_kl.sum() / denom
        kl_metric = kl_loss.item()

        return kl_loss, kl_metric
