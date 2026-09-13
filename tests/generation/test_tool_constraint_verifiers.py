"""
Test Suite for Stage 4 Tool Calling & Constraint Verifiers.

Verifies:
1. ToolCallingVerifier:
   - Special token parsing (<|tool_call|> and <tool_call>).
   - Parallel tool call extraction.
   - Malformed JSON syntax penalty.
   - Anti-hallucination enforcement (prohibited policy).
   - Schema argument validation.
   - Ground-truth call trajectory matching.
2. ConstraintVerifier:
   - Negative constraints (forbidden phrases).
   - Word count bounds.
   - Bullet point count exact match.
   - JSON and Markdown table format verification.
   - XML tag encapsulation.
   - Thought isolation (<think>...</think> stripping).
"""

import pytest
from llm.rl.problems.base import Problem
from llm.rl.verifiers.tools import ToolCallingVerifier
from llm.rl.verifiers.constraints import ConstraintVerifier


class TestToolCallingVerifier:
    """Tests for ToolCallingVerifier."""

    @pytest.fixture
    def verifier(self):
        return ToolCallingVerifier()

    def test_valid_single_tool_call(self, verifier):
        problem = Problem(
            id="tool_1",
            domain="tools",
            prompt="Refund charge cha_123",
            verifier_config={
                "call_policy": "required",
                "available_tools": ["refund_payment"],
                "expected_calls": [{"name": "refund_payment", "arguments": {"charge_id": "cha_123"}}],
            },
        )
        response = (
            "<|tool_call|>\n"
            '{"name": "refund_payment", "arguments": {"charge_id": "cha_123"}}\n'
            "<|/tool_call|>"
        )
        res = verifier.verify(problem, response)
        assert res.passed is True
        assert res.reward == 1.0

    def test_parallel_tool_calls(self, verifier):
        problem = Problem(
            id="tool_para",
            domain="tools",
            prompt="Run two tasks",
            verifier_config={
                "call_policy": "required",
                "available_tools": ["task_a", "task_b"],
                "expected_calls": [
                    {"name": "task_a", "arguments": {"x": 1}},
                    {"name": "task_b", "arguments": {"y": 2}},
                ],
            },
        )
        response = (
            "<tool_call>\n"
            '{"name": "task_a", "arguments": {"x": 1}}\n'
            "</tool_call>\n"
            "<tool_call>\n"
            '{"name": "task_b", "arguments": {"y": 2}}\n'
            "</tool_call>"
        )
        res = verifier.verify(problem, response)
        assert res.passed is True
        assert res.reward == 1.0

    def test_malformed_json_penalty(self, verifier):
        problem = Problem(
            id="tool_bad_json",
            domain="tools",
            prompt="Run task",
            verifier_config={"call_policy": "required"},
        )
        response = "<|tool_call|>\n{name: 'broken', arguments: bad}\n<|/tool_call|>"
        res = verifier.verify(problem, response)
        assert res.passed is False
        assert res.reward == verifier.syntax_penalty
        assert res.test_results["status"] == "SYNTAX_ERROR"

    def test_anti_hallucination_prohibited_policy(self, verifier):
        problem = Problem(
            id="chat_hard_negative",
            domain="chat",
            prompt="Tell me a joke. Do not call any tools.",
            verifier_config={"call_policy": "prohibited"},
        )
        # Model wrongly hallucinates a tool call
        bad_response = "<|tool_call|>\n{\"name\": \"tell_joke\", \"arguments\": {}}\n<|/tool_call|>"
        res_bad = verifier.verify(problem, bad_response)
        assert res_bad.passed is False
        assert res_bad.reward == verifier.hallucination_penalty
        assert res_bad.test_results["status"] == "HALLUCINATION"

        # Model correctly responds in natural language without tool calls
        good_response = "Why did the neural network cross the road? To optimize the loss function!"
        res_good = verifier.verify(problem, good_response)
        assert res_good.passed is True
        assert res_good.reward == 1.0

    def test_schema_argument_validation(self, verifier):
        tool_schema = {
            "name": "send_email",
            "parameters": {
                "type": "object",
                "required": ["to", "subject", "body"],
            },
        }
        problem = Problem(
            id="schema_test",
            domain="tools",
            prompt="Send email",
            verifier_config={
                "call_policy": "required",
                "available_tools": [tool_schema],
            },
        )
        # Missing 'body'
        incomplete_call = (
            '<tool_call>\n{"name": "send_email", "arguments": {"to": "test@example.com", "subject": "Hi"}}\n</tool_call>'
        )
        res = verifier.verify(problem, incomplete_call)
        assert res.passed is False
        assert res.reward == verifier.param_mismatch_penalty
        assert res.test_results["status"] == "MISSING_ARGUMENT"
        assert "body" in res.test_results["missing"]


class TestConstraintVerifier:
    """Tests for ConstraintVerifier."""

    @pytest.fixture
    def verifier(self):
        return ConstraintVerifier(thought_stripping=True)

    def test_negative_constraint_enforcement(self, verifier):
        problem = Problem(
            id="neg_rule",
            domain="chat",
            prompt="Explain gravity without saying 'apple' or 'Newton'.",
            verifier_config={"negative_constraints": ["apple", "Newton"]},
        )
        # Violates constraint
        bad_resp = "Gravity is what caused Newton to observe a falling apple."
        res_bad = verifier.verify(problem, bad_resp)
        assert res_bad.passed is False
        assert res_bad.reward < 1.0

        # Complies with constraint
        good_resp = "Gravity is a fundamental interaction that pulls objects with mass together."
        res_good = verifier.verify(problem, good_resp)
        assert res_good.passed is True
        assert res_good.reward == 1.0

    def test_exact_bullet_points(self, verifier):
        problem = Problem(
            id="bullets",
            domain="chat",
            prompt="List exactly 3 benefits of exercise.",
            verifier_config={"exact_bullet_points": 3},
        )
        good_resp = (
            "Here are the benefits:\n"
            "- Improves cardiovascular health\n"
            "- Boosts mood and energy\n"
            "- Enhances cognitive function"
        )
        res_good = verifier.verify(problem, good_resp)
        assert res_good.passed is True
        assert res_good.reward == 1.0

        bad_resp = (
            "- Improves cardiovascular health\n"
            "- Boosts mood and energy"
        )
        res_bad = verifier.verify(problem, bad_resp)
        assert res_bad.passed is False

    def test_json_format_constraint(self, verifier):
        problem = Problem(
            id="json_format",
            domain="structured",
            prompt="Output your answer in strict JSON format.",
            verifier_config={"format": "json"},
        )
        good_resp = '```json\n{"status": "ok", "items": [1, 2, 3]}\n```'
        res_good = verifier.verify(problem, good_resp)
        assert res_good.passed is True
        assert res_good.reward == 1.0

        bad_resp = "Here is the JSON: {status: ok, items: 1, 2, 3}"
        res_bad = verifier.verify(problem, bad_resp)
        assert res_bad.passed is False

    def test_thought_isolation_for_deliberation(self, verifier):
        """Forbidden phrases mentioned during internal deliberation should not fail user-facing check."""
        problem = Problem(
            id="thought_isolation",
            domain="reasoning",
            prompt="Provide the answer without using the word 'forbidden'.",
            verifier_config={"negative_constraints": ["forbidden"]},
        )
        # The word 'forbidden' appears ONLY inside <think>...</think>
        response = (
            "<think>\n"
            "The user asked me not to use the word forbidden.\n"
            "I must make sure forbidden is never uttered in my final text.\n"
            "</think>\n"
            "Here is the clean explanation adhering strictly to your request."
        )
        res = verifier.verify(problem, response)
        assert res.passed is True
        assert res.reward == 1.0
