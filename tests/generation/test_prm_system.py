"""
Test Suite for Process Reward Model (PRM) & Perturbation Data Generator (Phase 3).

Verifies:
1. ProcessRewardModel output shape and strictly bounded [-1.0, +1.0] activations.
2. StepRewardAggregator enforcing verifier priority (broken code never beats working code).
3. PRMPerturbationEngine step segmentation and operator mutations.
4. End-to-end generation of labeled PRM training pairs verified via CodingVerifier.
"""

import pytest
import torch

from llm.rl.problems.base import Problem
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.verifiers.prm_model import ProcessRewardModel, StepRewardAggregator, PRMConfig
from llm.rl.verifiers.prm_data_generator import PRMPerturbationEngine, PRMStep, PRMTrajectory


class TestPRMSystem:
    """Test suite validating the PRM architecture and self-supervised data generator."""

    def test_prm_model_forward_and_bounds(self):
        """Verify PRM output shape and strict [-1.0, 1.0] range."""
        config = PRMConfig(d_model=64, hidden_dim=32, dropout=0.0)
        prm = ProcessRewardModel(config)
        prm.eval()

        batch_size = 3
        num_steps = 5
        x = torch.randn(batch_size, num_steps, 64)

        with torch.no_grad():
            scores = prm(x)

        assert scores.shape == (batch_size, num_steps)
        assert (scores >= -1.0).all() and (scores <= 1.0).all(), "Scores must be bounded in [-1, 1]"

    def test_step_reward_aggregator_verifier_priority(self):
        """
        Verify that a failing solution (tests broken) can NEVER outscore a passing solution,
        even if the failing solution received glowing PRM step scores.
        """
        aggregator = StepRewardAggregator(lambda_prm=0.2, failure_penalty_cap=0.4)

        # Candidate A: Solved correctly, but slightly clumsy reasoning (step scores: [0.1, 0.2, 0.1])
        res_a = aggregator.aggregate(
            terminal_passed=True,
            terminal_reward=1.0,
            step_scores=[0.1, 0.2, 0.1],
        )

        # Candidate B: Failed unit tests, but PRM thought each step looked great (step scores: [0.9, 0.9, 0.9])
        res_b = aggregator.aggregate(
            terminal_passed=False,
            terminal_reward=0.0,
            step_scores=[0.9, 0.9, 0.9],
        )

        assert res_a["combined_score"] > 1.0
        assert res_b["combined_score"] <= 0.4
        assert res_a["combined_score"] > res_b["combined_score"], (
            "Verifier ground truth must strictly take priority over PRM scores!"
        )

    def test_prm_perturbation_engine_step_segmentation(self):
        """Verify code segmentation into discrete statements."""
        engine = PRMPerturbationEngine()
        code = (
            "def add(a, b):\n"
            "    res = a + b\n"
            "    return res\n"
        )
        steps = engine.segment_into_steps(code)
        assert len(steps) == 3
        assert steps[0] == "def add(a, b):"
        assert steps[1] == "    res = a + b"
        assert steps[2] == "    return res"

    def test_prm_perturbation_operator_mutation(self):
        """Verify operator replacement in intermediate step."""
        engine = PRMPerturbationEngine()
        mutated, was_mutated = engine.perturb_step("    res = a + b")
        assert was_mutated is True
        assert " - " in mutated

    def test_end_to_end_prm_training_pair_generation(self):
        """
        Verify end-to-end generation of positive and negative training pairs
        using real sandbox execution against unit tests.
        """
        problem = Problem(
            id="test_diff",
            domain="coding",
            prompt="Write diff(a, b) returning a - b.",
            verifier_config={
                "test_code": "assert diff(10, 3) == 7\nassert diff(5, 5) == 0"
            },
        )
        verifier = CodingVerifier(timeout_seconds=2.0)
        engine = PRMPerturbationEngine()

        verified_code = (
            "def diff(a, b):\n"
            "    res = a - b\n"
            "    return res\n"
        )

        pos_traj, neg_traj = engine.generate_training_pair(problem, verified_code, verifier)

        # 1. Positive trajectory checks
        assert pos_traj.terminal_passed is True
        assert all(s.label == 1.0 for s in pos_traj.steps)

        # 2. Negative trajectory checks
        assert neg_traj is not None
        assert neg_traj.terminal_passed is False
        assert any(s.label == -1.0 and s.is_perturbed for s in neg_traj.steps)

        # Confirm that the perturbed line has label -1.0
        faulty_steps = [s for s in neg_traj.steps if s.is_perturbed]
        assert len(faulty_steps) == 1
        assert faulty_steps[0].label == -1.0
        assert "+" in faulty_steps[0].step_text  # Changed '-' to '+'
