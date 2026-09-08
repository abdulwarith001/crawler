"""
Production Sparse Mixture-of-Experts (MoE) Subsystem for Nylon Architecture.

Implements:
- MoERouter with Top-k Gating, Router Jitter, Auxiliary Load Balancing Loss, and Router Z-Loss.
- MoEFeedForward with N SwiGLU/GELU Experts, Capacity Management, and Precise Residual Fallback:
    y = sum_{e in Admitted} w_e * Expert_e(x) + sum_{e in Overflow} w_e * x
"""

import math
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.config.model_config import ModelConfig
from .config import FeedForwardConfig
from .exceptions import InvalidFeedForwardError
from .feed_forward import GPTFeedForward


class MoERouter(nn.Module):
    """
    Top-k Gating Router with Auxiliary Load Balancing Loss and Router Z-Loss.
    
    Attributes:
        d_model: Input hidden dimension.
        num_experts: Total number of experts N.
        top_k: Number of active experts per token k.
        jitter_eps: Multiplicative/additive jitter magnitude during training.
        aux_loss_coef: Scaling coefficient for load balancing auxiliary loss.
        z_loss_coef: Scaling coefficient for router z-loss preventing logit drift.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int = 8,
        top_k: int = 2,
        jitter_eps: float = 0.0,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise InvalidFeedForwardError(f"num_experts must be >= 1, got {num_experts}")
        if not (1 <= top_k <= num_experts):
            raise InvalidFeedForwardError(
                f"top_k must be in [1, num_experts ({num_experts})], got {top_k}"
            )

        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.jitter_eps = jitter_eps
        self.aux_loss_coef = aux_loss_coef
        self.z_loss_coef = z_loss_coef

        # Router linear projection
        self.gate = nn.Linear(d_model, num_experts, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass computing routing logits, top-k expert indices, weights, and losses.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model) or (num_tokens, d_model).
            
        Returns:
            top_weights: Softmax normalized weights for top-k experts (num_tokens, top_k).
            top_indices: Indices of selected experts (num_tokens, top_k).
            metrics: Dictionary containing 'aux_loss', 'z_loss', 'routing_entropy',
                     'expert_load_std', 'expert_load_max'.
        """
        original_shape = x.shape
        if x.dim() == 3:
            num_tokens = original_shape[0] * original_shape[1]
            flat_x = x.reshape(num_tokens, self.d_model)
        else:
            num_tokens = original_shape[0]
            flat_x = x

        # 1. Compute raw gating logits: (num_tokens, num_experts)
        logits = self.gate(flat_x)

        # 2. Apply router jitter during training if configured
        if self.training and self.jitter_eps > 0.0:
            jitter = torch.empty_like(logits).uniform_(1.0 - self.jitter_eps, 1.0 + self.jitter_eps)
            logits = logits * jitter

        # 3. Router Z-Loss: log^2(sum(exp(logits))) to prevent logit explosion in BF16
        # log(sum(exp(logits))) is logsumexp
        log_z = torch.logsumexp(logits, dim=-1)  # (num_tokens,)
        z_loss = self.z_loss_coef * torch.mean(log_z ** 2)

        # 4. Dense Softmax probabilities across all experts
        probs = F.softmax(logits, dim=-1)  # (num_tokens, num_experts)

        # 5. Top-k Selection
        top_weights, top_indices = torch.topk(probs, k=self.top_k, dim=-1)

        # 6. Re-normalize top-k weights so each token's weights sum to 1.0
        weights_sum = top_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        top_weights = top_weights / weights_sum

        # 7. Auxiliary Load Balancing Loss: L_aux = aux_loss_coef * N * sum(f_i * P_i)
        # f_i: fraction of tokens routed to expert i (based on top-1 or top-k assignment)
        # We compute f_i over all top-k assignments:
        one_hot_mask = F.one_hot(top_indices, num_classes=self.num_experts).float()  # (num_tokens, top_k, num_experts)
        expert_mask = one_hot_mask.sum(dim=1)  # (num_tokens, num_experts), 1 if routed to expert i, 0 otherwise
        f = expert_mask.mean(dim=0)  # (num_experts,)
        P = probs.mean(dim=0)        # (num_experts,)
        aux_loss = self.aux_loss_coef * self.num_experts * torch.sum(f * P)

        # 8. Telemetry Metrics
        entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1).mean()
        expert_load_std = f.std()
        expert_load_max = f.max()

        metrics = {
            "aux_loss": aux_loss,
            "z_loss": z_loss,
            "routing_entropy": entropy.detach(),
            "expert_load_std": expert_load_std.detach(),
            "expert_load_max": expert_load_max.detach(),
        }

        return top_weights, top_indices, metrics


class MoEFeedForward(nn.Module):
    """
    Production Sparse Mixture-of-Experts FeedForward Network.
    
    Contains N SwiGLU / GELU experts with dynamic capacity management and
    residual fallback for overflow tokens.
    
    Formula:
        y = sum_{e in Admitted} w_e * Expert_e(x) + sum_{e in Overflow} w_e * x
    """

    def __init__(
        self,
        config: Union[ModelConfig, FeedForwardConfig],
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
        jitter_eps: float = 0.0,
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        if isinstance(config, ModelConfig):
            self.model_config = config
            self.ffn_config = FeedForwardConfig.from_model_config(config)
            # Override from ModelConfig attributes if present
            self.num_experts = getattr(config, "num_experts", num_experts)
            self.top_k = getattr(config, "top_k_experts", top_k)
            self.capacity_factor = getattr(config, "moe_capacity_factor", capacity_factor)
            self.aux_loss_coef = getattr(config, "moe_aux_loss_coef", aux_loss_coef)
            self.z_loss_coef = getattr(config, "moe_router_z_loss_coef", z_loss_coef)
            self.jitter_eps = getattr(config, "moe_router_jitter", jitter_eps)
        elif isinstance(config, FeedForwardConfig):
            self.model_config = None
            self.ffn_config = config
            self.num_experts = num_experts
            self.top_k = top_k
            self.capacity_factor = capacity_factor
            self.aux_loss_coef = aux_loss_coef
            self.z_loss_coef = z_loss_coef
            self.jitter_eps = jitter_eps
        else:
            raise InvalidFeedForwardError(f"Unsupported config type: {type(config)}")

        d_model = self.ffn_config.embedding_dim

        # 1. Router
        self.router = MoERouter(
            d_model=d_model,
            num_experts=self.num_experts,
            top_k=self.top_k,
            jitter_eps=self.jitter_eps,
            aux_loss_coef=self.aux_loss_coef,
            z_loss_coef=self.z_loss_coef,
            bias=self.ffn_config.bias,
        )

        # 2. Pool of N independent FeedForward experts
        self.experts = nn.ModuleList([
            GPTFeedForward(
                self.model_config if self.model_config is not None else self.ffn_config,
                init_scheme=init_scheme,
                seed=(seed + i * 1000) if seed is not None else None,
            )
            for i in range(self.num_experts)
        ])

        self.last_metrics: Dict[str, torch.Tensor] = {}

    @property
    def embedding_dim(self) -> int:
        return self.ffn_config.embedding_dim

    @property
    def mlp_hidden_dim(self) -> int:
        return self.ffn_config.mlp_hidden_dim

    def apply_residual_scaling(self, scale_factor: float) -> None:
        """Scale residual output projection weights across all experts."""
        with torch.no_grad():
            for expert in self.experts:
                expert.c_proj.weight.mul_(scale_factor)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass dispatching tokens to top-k experts with capacity limit & residual fallback.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model).
            
        Returns:
            Output tensor (batch_size, seq_len, d_model).
        """
        batch_size, seq_len, d_model = x.shape
        num_tokens = batch_size * seq_len
        flat_x = x.reshape(num_tokens, d_model)

        # 1. Route tokens
        top_weights, top_indices, metrics = self.router(flat_x)
        self.last_metrics = metrics

        # 2. Calculate capacity per expert: C = ceil(capacity_factor * (k * num_tokens / N))
        if self.capacity_factor is not None and self.capacity_factor > 0:
            capacity = math.ceil(self.capacity_factor * (self.top_k * num_tokens / self.num_experts))
        else:
            capacity = num_tokens  # Infinite capacity

        # 3. Dispatch and compute
        # Output accumulator initialized to zeros: (num_tokens, d_model)
        output = torch.zeros_like(flat_x)
        total_overflow_tokens = 0
        total_routed_slots = num_tokens * self.top_k

        for expert_idx, expert in enumerate(self.experts):
            # Find tokens assigned to this expert (can be in any of the top_k positions)
            # assigned_positions: tuple of (token_indices, k_slot_indices)
            token_mask = (top_indices == expert_idx)  # (num_tokens, top_k)
            if not token_mask.any():
                continue

            # Non-zero token indices: which tokens picked this expert
            token_idx_indices, k_indices = torch.where(token_mask)
            num_assigned = token_idx_indices.shape[0]

            # Extract corresponding gating weights: w_e for this token
            assigned_weights = top_weights[token_idx_indices, k_indices].unsqueeze(-1)  # (num_assigned, 1)

            if num_assigned <= capacity:
                # All assigned tokens fit within capacity: Admitted
                admitted_x = flat_x[token_idx_indices]  # (num_assigned, d_model)
                expert_out = expert(admitted_x)         # (num_assigned, d_model)
                output.index_add_(0, token_idx_indices, assigned_weights * expert_out)
            else:
                # Tokens exceed capacity: Admitted vs Overflow
                # Admitted: first `capacity` tokens
                admitted_indices = token_idx_indices[:capacity]
                admitted_weights = assigned_weights[:capacity]
                admitted_x = flat_x[admitted_indices]
                expert_out = expert(admitted_x)
                output.index_add_(0, admitted_indices, admitted_weights * expert_out)

                # Overflow: remaining tokens receive direct residual fallback (w_e * x)
                overflow_indices = token_idx_indices[capacity:]
                overflow_weights = assigned_weights[capacity:]
                overflow_x = flat_x[overflow_indices]
                output.index_add_(0, overflow_indices, overflow_weights * overflow_x)

                total_overflow_tokens += (num_assigned - capacity)

        # 4. Track overflow rate
        overflow_rate = float(total_overflow_tokens) / float(max(1, total_routed_slots))
        self.last_metrics["overflow_rate"] = torch.tensor(overflow_rate, device=x.device)

        return output.reshape(batch_size, seq_len, d_model)
