"""
Test Suite for Benchmark & Telemetry Matrix (Phase 5).

Verifies:
1. Architectural comparison (Total vs Active parameters, compute efficiency ratio).
2. Live MoE telemetry extraction (aux_loss, z_loss, routing entropy, expert load std).
3. Test-time reasoning scaling across budgets N in {1, 4, 8}.
"""

import pytest
import torch

from cli.eval.benchmark_matrix import BenchmarkMatrixEvaluator, ArchitectureMetrics, TelemetryMetrics
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.rl.problems.base import Problem
from llm.rl.verifiers.coding import CodingVerifier


class TestBenchmarkMatrix:
    """Test suite validating the benchmark matrix and telemetry engine."""

    def test_architecture_metrics_computation(self):
        """Verify accurate calculation of dense vs MoE parameters and efficiency ratio."""
        evaluator = BenchmarkMatrixEvaluator()

        dense_cfg = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=4,
            num_heads=4,
            use_moe=False,
        )
        moe_cfg = ModelConfig(
            vocab_size=1000,
            context_length=64,
            embedding_dim=128,
            num_layers=4,
            num_heads=4,
            use_moe=True,
            num_experts=8,
            top_k_experts=2,
            moe_every_n_layers=2,
        )

        metrics = evaluator.compute_architecture_metrics(dense_cfg, moe_cfg)

        assert metrics.dense_total_params > 0
        assert metrics.moe_total_params > metrics.dense_total_params
        assert metrics.parameter_scaling_factor > 1.0
        # Active params per token should be substantially less than total params
        assert metrics.moe_active_params < metrics.moe_total_params
        assert metrics.compute_efficiency_ratio > 1.0

    def test_moe_telemetry_extraction(self):
        """Verify live extraction of routing health telemetry."""
        evaluator = BenchmarkMatrixEvaluator()

        moe_cfg = ModelConfig(
            vocab_size=500,
            context_length=32,
            embedding_dim=64,
            num_layers=2,
            num_heads=2,
            use_moe=True,
            num_experts=4,
            top_k_experts=2,
            moe_every_n_layers=1,
            seed=42,
        )
        moe_model = GPTModel(moe_cfg, seed=42)

        telemetry = evaluator.evaluate_moe_telemetry(moe_model, batch_size=2, seq_len=8)

        assert telemetry.aux_loss >= 0.0
        assert telemetry.z_loss >= 0.0
        assert telemetry.routing_entropy > 0.0
        assert telemetry.expert_load_std >= 0.0
        assert telemetry.expert_load_max > 0.0
        assert 0.0 <= telemetry.overflow_rate <= 1.0

    def test_test_time_scaling_evaluation(self):
        """Verify pass@N curve calculation across search budgets."""
        evaluator = BenchmarkMatrixEvaluator()
        verifier = CodingVerifier(timeout_seconds=2.0)

        # 2 problems
        p1 = Problem(
            id="p1",
            domain="coding",
            prompt="Write return_1() -> 1",
            verifier_config={"test_code": "assert return_1() == 1"},
        )
        p2 = Problem(
            id="p2",
            domain="coding",
            prompt="Write return_2() -> 2",
            verifier_config={"test_code": "assert return_2() == 2"},
        )

        # Candidate generator where problem 1 passes at idx 0, problem 2 passes at idx 2
        generators = {
            "p1": lambda idx: "def return_1(): return 1",  # passes on idx 0
            "p2": lambda idx: "def return_2(): return 2" if idx >= 2 else "def return_2(): return 0",
        }

        curve = evaluator.evaluate_test_time_scaling(
            problems=[p1, p2],
            verifier=verifier,
            candidate_generators=generators,
            budgets=[1, 4],
        )

        assert 1 in curve
        assert 4 in curve
        # At N=1: p1 passes (50%), p2 fails -> 50.0%
        assert curve[1] == 50.0
        # At N=4: both pass -> 100.0%
        assert curve[4] == 100.0
        assert curve[4] > curve[1], "Increasing budget N must improve pass rate!"
