"""
Test Suite for Test-Time Compute & Verifier-Filtered Best-of-N Search (Phase 4).

Verifies:
1. Ground-Truth Verifier Gate: Passing candidates are strictly preferred over failing ones.
2. PRM Tie-Breaking: Superior step-level reasoning breaks ties between passing candidates.
3. Fallback selection when zero candidates pass unit tests.
4. Statistical expected pass rate scaling with candidate count N.
"""

import pytest
import torch

from llm.rl.problems.base import Problem
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.verifiers.prm_model import ProcessRewardModel, PRMConfig
from llm.rl.search.best_of_n import BestOfNSampler, SearchConfig


class TestTestTimeSearch:
    """Test suite validating Best-of-N search and verifier-filtered ranking."""

    @pytest.fixture
    def coding_problem(self):
        return Problem(
            id="test_mul",
            domain="coding",
            prompt="Write mul(a, b) returning a * b.",
            verifier_config={
                "test_code": "assert mul(3, 4) == 12\nassert mul(-2, 5) == -10\nassert mul(0, 9) == 0"
            },
        )

    def test_verifier_gate_prioritizes_passing_over_failing(self, coding_problem):
        """Verify candidate that passes unit tests always beats failing candidate."""
        verifier = CodingVerifier(timeout_seconds=2.0)
        sampler = BestOfNSampler(SearchConfig(num_candidates=2))

        # Candidate 0: Broken code (returns a + b)
        cand_0 = "<think>Let me add</think>\ndef mul(a, b):\n    return a + b"
        # Candidate 1: Correct code (returns a * b)
        cand_1 = "<think>Multiply a and b</think>\ndef mul(a, b):\n    return a * b"

        candidates = [cand_0, cand_1]
        res = sampler.run_search(
            problem=coding_problem,
            verifier=verifier,
            candidate_generator=lambda idx: candidates[idx],
        )

        assert res.best_candidate.candidate_id == 1
        assert res.best_candidate.passed is True
        assert res.pass_at_k is True
        assert "1/2 passed verifier" in res.selection_reason

    def test_prm_tie_breaking_among_passing_candidates(self, coding_problem):
        """Verify PRM selects the cleaner, higher-scored reasoning among two passing codes."""
        verifier = CodingVerifier(timeout_seconds=2.0)
        prm = ProcessRewardModel(PRMConfig(d_model=64, hidden_dim=32, dropout=0.0))
        # Initialize with positive weights so larger embeddings strictly produce higher scores
        with torch.no_grad():
            prm.mlp[0].weight.fill_(0.05)
            prm.mlp[0].bias.zero_()
            prm.mlp[3].weight.fill_(0.05)
            prm.mlp[3].bias.zero_()
        prm.eval()
        sampler = BestOfNSampler(SearchConfig(num_candidates=2, lambda_prm=0.3), prm=prm)

        # Both solutions are mathematically correct, but candidate 1 has better reasoning steps
        cand_0 = "<think>Step 1</think>\ndef mul(a, b):\n    return a * b"
        cand_1 = "<think>Step 1\nStep 2</think>\ndef mul(a, b):\n    return a * b"

        # Mock encoder giving candidate 1 higher PRM representations
        def mock_step_encoder(steps):
            if len(steps) == 1:
                return torch.zeros(1, 64) - 1.0  # Lower score
            return torch.zeros(len(steps), 64) + 1.0  # Higher score

        candidates = [cand_0, cand_1]
        res = sampler.run_search(
            problem=coding_problem,
            verifier=verifier,
            candidate_generator=lambda idx: candidates[idx],
            step_encoder=mock_step_encoder,
        )

        assert res.num_passed == 2
        # Candidate 1 had higher PRM step scores -> wins the tie-break
        assert res.best_candidate.candidate_id == 1
        assert res.best_candidate.combined_score > res.all_candidates[0].combined_score

    def test_fallback_selection_when_all_fail(self, coding_problem):
        """Verify graceful fallback to highest PRM partial score when all candidates fail."""
        verifier = CodingVerifier(timeout_seconds=2.0)
        sampler = BestOfNSampler(SearchConfig(num_candidates=2))

        # Both fail unit tests
        cand_0 = "<think>Broken 1</think>\ndef mul(a, b):\n    return a + 99"
        cand_1 = "<think>Broken 2</think>\ndef mul(a, b):\n    return a - 99"

        candidates = [cand_0, cand_1]
        res = sampler.run_search(
            problem=coding_problem,
            verifier=verifier,
            candidate_generator=lambda idx: candidates[idx],
        )

        assert res.num_passed == 0
        assert res.pass_at_k is False
        assert "All 2 candidates failed verifier" in res.selection_reason
        assert res.best_candidate.combined_score <= 0.40  # Respects failure penalty cap

    def test_statistical_scaling_with_candidate_count(self, coding_problem):
        """
        Verify that increasing N improves expected pass rate.
        If a single try has 50% success probability, pass@4 should be > pass@1.
        """
        verifier = CodingVerifier(timeout_seconds=2.0)

        # Alternates fail, pass, fail, pass...
        def generator(idx):
            if idx % 2 == 0:
                return "<think>Broken</think>\ndef mul(a, b): return a + b"
            return "<think>Working</think>\ndef mul(a, b): return a * b"

        # N = 1 (candidate 0, which fails)
        sampler_1 = BestOfNSampler(SearchConfig(num_candidates=1))
        res_1 = sampler_1.run_search(coding_problem, verifier, generator)
        assert res_1.pass_at_k is False

        # N = 2 (includes candidate 1, which passes!)
        sampler_2 = BestOfNSampler(SearchConfig(num_candidates=2))
        res_2 = sampler_2.run_search(coding_problem, verifier, generator)
        assert res_2.pass_at_k is True
        assert res_2.best_candidate.passed is True
