"""
Comprehensive Benchmark & Telemetry Matrix for Nylon Sparse MoE and Reasoning Stack.

Evaluates:
1. Architectural Scaling: Dense vs Sparse MoE Total vs Active parameters and efficiency ratios.
2. MoE Telemetry: Auxiliary loss, router z-loss, routing entropy, expert load balance, overflow rates.
3. Test-Time Reasoning Scaling: Empirical pass rate curve across budgets N in {1, 4, 8}.
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.rl.problems.base import Problem
from llm.rl.search.best_of_n import BestOfNSampler, SearchConfig, SearchResult
from llm.rl.verifiers.base import Verifier
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.verifiers.prm_model import ProcessRewardModel, PRMConfig


@dataclass
class ArchitectureMetrics:
    """Architectural comparison metrics between Dense and MoE."""
    dense_total_params: int
    moe_total_params: int
    moe_active_params: int
    parameter_scaling_factor: float  # moe_total / dense_total
    compute_efficiency_ratio: float  # moe_total / moe_active


@dataclass
class TelemetryMetrics:
    """MoE routing health and stability metrics."""
    aux_loss: float
    z_loss: float
    routing_entropy: float
    expert_load_std: float
    expert_load_max: float
    overflow_rate: float


class BenchmarkMatrixEvaluator:
    """
    Unified evaluator for Nylon Sparse MoE and Test-Time Reasoning.
    """

    def _calculate_model_params(self, cfg: ModelConfig) -> int:
        """Analytically compute total parameters from ModelConfig without instantiating weights."""
        d = cfg.embedding_dim
        v = cfg.vocab_size
        l = cfg.context_length
        mlp = cfg.mlp_hidden_dim or (4 * d)
        b = 1 if cfg.bias else 0
        h_q = cfg.num_heads
        h_kv = cfg.num_kv_heads or cfg.num_heads
        d_k = d // h_q
        d_kv = h_kv * d_k

        token_emb = v * d
        pos_emb = 0 if cfg.rotary_embeddings else (l * d)
        embed_params = token_emb + pos_emb
        attn_params = (d * d + b * d) + 2 * (d * d_kv + b * d_kv) + (d * d + b * d)
        ln_params = 2 * (d if "rms" in cfg.norm_type.lower() else 2 * d)

        is_swiglu = cfg.activation.lower() in ["swiglu", "swi_glu"]
        if is_swiglu:
            single_mlp_params = 2 * (d * mlp + b * mlp) + (mlp * d + b * d)
        else:
            single_mlp_params = (d * mlp + b * mlp) + (mlp * d + b * d)

        layers_params = 0
        for layer_idx in range(cfg.num_layers):
            layer_base = attn_params + ln_params
            if cfg.is_moe_layer(layer_idx):
                router_params = d * cfg.num_experts + (cfg.num_experts if b else 0)
                expert_mlp = cfg.num_experts * single_mlp_params + router_params
            else:
                expert_mlp = single_mlp_params
            layers_params += (layer_base + expert_mlp)

        final_ln = d if "rms" in cfg.norm_type.lower() else 2 * d
        head_params = 0 if cfg.tie_embeddings else (d * v + b * v)
        return embed_params + layers_params + final_ln + head_params

    def compute_architecture_metrics(
        self,
        dense_config: ModelConfig,
        moe_config: ModelConfig,
    ) -> ArchitectureMetrics:
        """
        Calculate total and active parameter counts for Dense vs MoE models.
        """
        # Support both GPTModel instances and ModelConfig definitions
        if isinstance(dense_config, GPTModel):
            dense_total = dense_config.num_parameters
            dense_cfg = dense_config.config
        else:
            dense_cfg = dense_config
            dense_total = self._calculate_model_params(dense_cfg)

        if isinstance(moe_config, GPTModel):
            moe_total = moe_config.num_parameters
            moe_cfg = moe_config.config
        else:
            moe_cfg = moe_config
            moe_total = self._calculate_model_params(moe_cfg)

        # Calculate active parameters per token for MoE:
        # Embeddings + Norms + Attention + (k active experts on MoE layers) + (dense MLPs on other layers) + LM head
        d = moe_config.embedding_dim
        v = moe_config.vocab_size
        l = moe_config.context_length
        mlp = moe_config.mlp_hidden_dim or (4 * d)
        b = 1 if moe_config.bias else 0
        h_q = moe_config.num_heads
        h_kv = moe_config.num_kv_heads or moe_config.num_heads
        d_k = d // h_q
        d_kv = h_kv * d_k

        # Embeddings + Attention
        token_emb = v * d
        pos_emb = 0 if moe_config.rotary_embeddings else (l * d)
        embed_params = token_emb + pos_emb
        attn_params = (d * d + b * d) + 2 * (d * d_kv + b * d_kv) + (d * d + b * d)
        ln_params = 2 * (d if "rms" in moe_config.norm_type.lower() else 2 * d)

        is_swiglu = moe_config.activation.lower() in ["swiglu", "swi_glu"]
        if is_swiglu:
            single_mlp_params = 2 * (d * mlp + b * mlp) + (mlp * d + b * d)
        else:
            single_mlp_params = (d * mlp + b * mlp) + (mlp * d + b * d)

        active_layers_params = 0
        for layer_idx in range(moe_config.num_layers):
            layer_base = attn_params + ln_params
            if moe_config.is_moe_layer(layer_idx):
                # k active experts + router
                router_params = d * moe_config.num_experts + (moe_config.num_experts if b else 0)
                active_mlp = moe_config.top_k_experts * single_mlp_params + router_params
            else:
                active_mlp = single_mlp_params
            active_layers_params += (layer_base + active_mlp)

        final_ln = d if "rms" in moe_config.norm_type.lower() else 2 * d
        head_params = 0 if moe_config.tie_embeddings else (d * v + b * v)

        moe_active = embed_params + active_layers_params + final_ln + head_params

        return ArchitectureMetrics(
            dense_total_params=dense_total,
            moe_total_params=moe_total,
            moe_active_params=moe_active,
            parameter_scaling_factor=round(moe_total / max(1, dense_total), 2),
            compute_efficiency_ratio=round(moe_total / max(1, moe_active), 2),
        )

    def evaluate_moe_telemetry(
        self,
        moe_model: GPTModel,
        batch_size: int = 2,
        seq_len: int = 16,
    ) -> TelemetryMetrics:
        """
        Extract live routing health metrics from an MoE model forward pass.
        """
        moe_model.eval()
        dummy_tokens = torch.randint(0, moe_model.config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            _ = moe_model(dummy_tokens)

        losses = moe_model.get_moe_losses()

        # Collect expert load statistics across all MoE layers
        load_stds = []
        load_maxs = []
        for block in moe_model.blocks:
            if getattr(block, "is_moe", False) and hasattr(block, "router_metrics"):
                m = block.router_metrics
                if "expert_load_std" in m:
                    load_stds.append(m["expert_load_std"].item())
                if "expert_load_max" in m:
                    load_maxs.append(m["expert_load_max"].item())

        avg_std = sum(load_stds) / len(load_stds) if load_stds else 0.0
        avg_max = sum(load_maxs) / len(load_maxs) if load_maxs else 0.0

        return TelemetryMetrics(
            aux_loss=round(losses["aux_loss"].item(), 6),
            z_loss=round(losses["z_loss"].item(), 6),
            routing_entropy=round(losses["routing_entropy"].item(), 4),
            expert_load_std=round(avg_std, 4),
            expert_load_max=round(avg_max, 4),
            overflow_rate=round(losses["overflow_rate"].item(), 4),
        )

    def evaluate_test_time_scaling(
        self,
        problems: List[Problem],
        verifier: Verifier,
        candidate_generators: Dict[str, Callable[[int], str]],
        budgets: List[int] = [1, 4, 8],
        prm: Optional[ProcessRewardModel] = None,
    ) -> Dict[int, float]:
        """
        Evaluate pass@N empirical scaling across candidate budgets.
        
        Returns:
            Dictionary mapping budget N -> pass_rate percentage (0.0 to 100.0).
        """
        scaling_curve: Dict[int, float] = {}

        for n in budgets:
            passed_count = 0
            sampler = BestOfNSampler(SearchConfig(num_candidates=n), prm=prm)

            for prob in problems:
                gen_fn = candidate_generators.get(prob.id, lambda idx: "")
                search_res = sampler.run_search(
                    problem=prob,
                    verifier=verifier,
                    candidate_generator=gen_fn,
                )
                if search_res.pass_at_k:
                    passed_count += 1

            pass_rate = (passed_count / len(problems)) * 100.0 if problems else 0.0
            scaling_curve[n] = round(pass_rate, 2)

        return scaling_curve
