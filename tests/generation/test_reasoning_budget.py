"""
Unit and Integration Test Suite for Deliberation Token Budget Controller (Phase 2).

Verifies:
1. Accurate separation of <think> deliberation from user-facing solution.
2. Forced </think> closure when deliberation tag is left open.
3. Budget limit tracking and budget_exceeded flag.
4. User thought-stripping for production chat.
5. End-to-end integration with CodingVerifier.
"""

import pytest
from llm.rl.problems.base import Problem
from llm.rl.trajectory.budget_controller import BudgetConfig, BudgetController, ReasoningResult
from llm.rl.verifiers.coding import CodingVerifier


class TestReasoningBudget:
    """Test suite validating deliberation budget control and thought sanitization."""

    def test_clean_thought_extraction(self):
        """Verify proper separation of <think>...</think> and solution."""
        raw_text = (
            "<think>\n"
            "The user wants a function that returns the square of n.\n"
            "Let's write: def square(n): return n * n\n"
            "</think>\n"
            "def square(n):\n"
            "    return n * n"
        )
        controller = BudgetController(BudgetConfig(thinking_budget=500, strip_thoughts_for_user=True))
        res = controller.process_completion(raw_text)

        assert "square of n" in res.reasoning_text
        assert "<think>" not in res.clean_solution
        assert "</think>" not in res.clean_solution
        assert "def square(n):" in res.clean_solution
        assert res.forced_closure is False
        assert res.budget_exceeded is False

    def test_unclosed_thought_forced_closure(self):
        """Verify unclosed <think> tag is safely closed to prevent infinite reasoning loop."""
        raw_text = (
            "<think>\n"
            "Still deliberating... thinking about edge cases...\n"
        )
        controller = BudgetController(BudgetConfig(force_closure_on_expiry=True, strip_thoughts_for_user=True))
        res = controller.process_completion(raw_text)

        assert res.forced_closure is True
        assert "Still deliberating" in res.reasoning_text
        assert res.clean_solution == "[No solution emitted after deliberation]"

    def test_budget_exceeded_flag(self):
        """Verify that exceeding token budget triggers budget_exceeded=True."""
        # Provide text with ~100 characters (~25 tokens) with a budget of only 5 tokens
        raw_text = (
            "<think>\n"
            "This is a very long chain of thought reasoning step that will easily exceed our tiny budget limit.\n"
            "</think>\n"
            "result = 42"
        )
        controller = BudgetController(BudgetConfig(thinking_budget=5))
        res = controller.process_completion(raw_text)

        assert res.budget_exceeded is True
        assert res.reasoning_tokens_used > 5
        assert "result = 42" in res.clean_solution

    def test_thought_stripping_toggle(self):
        """Verify that setting strip_thoughts_for_user=False exposes thoughts for research/debugging."""
        raw_text = "<think>Internal thought</think>Final answer"
        debug_controller = BudgetController(BudgetConfig(strip_thoughts_for_user=False))
        res = debug_controller.process_completion(raw_text)

        assert "<think>Internal thought</think>" in res.clean_solution

    def test_coding_verifier_integration(self):
        """Verify end-to-end integration where clean solution is evaluated by CodingVerifier."""
        problem = Problem(
            id="test_square",
            domain="coding",
            prompt="Write a function square(n) that returns n squared.",
            verifier_config={
                "test_code": "assert square(3) == 9\nassert square(-2) == 4\nassert square(0) == 0"
            },
        )
        verifier = CodingVerifier(timeout_seconds=2.0)

        # Candidate output with extensive thought + working code
        raw_output = (
            "<think>\n"
            "I need to compute the square of an integer n.\n"
            "Python implementation: def square(n): return n ** 2\n"
            "Edge cases: 0 -> 0, -2 -> 4. Looks solid.\n"
            "</think>\n"
            "```python\n"
            "def square(n):\n"
            "    return n ** 2\n"
            "```"
        )

        controller = BudgetController(BudgetConfig(thinking_budget=1024, strip_thoughts_for_user=True))
        res = controller.process_completion(raw_output, problem=problem, verifier=verifier)

        # The verifier should have executed the clean solution and passed
        assert res.verifier_result is not None
        assert res.verifier_result.passed is True
        assert res.verifier_result.reward == 1.0
        assert res.reasoning_tokens_used > 0
        assert res.budget_exceeded is False

        # Metadata dictionary check
        d = res.to_dict()
        assert d["verifier_passed"] is True
        assert d["verifier_reward"] == 1.0
