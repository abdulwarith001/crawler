"""
Unit Tests for the Rebuilt SFT Multi-Pillar Evaluation Platform.
Uses standard library unittest for zero-dependency execution.
"""

import unittest
from llm.sft.eval.models import (
    EvaluationRunSummary,
    PILLAR_WEIGHTS,
    SuiteResult,
)
from llm.sft.eval.tool_evaluator import ToolEvaluator, ToolTestCase
from llm.sft.eval.conversation_evaluator import ConversationEvaluator, ConversationProbe
from llm.sft.eval.constraint_evaluator import ConstraintEvaluator, ConstraintTestCase
from llm.sft.eval.reasoning_evaluator import ReasoningEvaluator, MathTask
from llm.sft.eval.code_evaluator import CodeEvaluator, CodingTask


class TestSFTEvalPlatform(unittest.TestCase):

    def setUp(self):
        self.tool_eval = ToolEvaluator()
        self.conv_eval = ConversationEvaluator()
        self.constraint_eval = ConstraintEvaluator()
        self.reasoning_eval = ReasoningEvaluator()
        self.code_eval = CodeEvaluator()

    # ─── 1. Tool Evaluator Tests ──────────────────────────────────────────────
    def test_tool_evaluator_valid_call(self):
        test_case = ToolTestCase(
            test_id="test_tool",
            prompt="Check CPU metrics",
            available_tools=[{"name": "get_cpu", "parameters": {"type": "object", "properties": {"type": {"type": "string"}}, "required": ["type"]}}],
            should_call_tool=True,
            expected_tool_name="get_cpu",
            required_args=["type"],
            simulated_tool_response={"cpu": 45.2},
        )
        def mock_gen(msgs):
            if "<|tool_response|>" in msgs[-1]["content"]:
                return "CPU is running at 45.2%."
            return '<|tool_call|>\n{"name": "get_cpu", "arguments": {"type": "all"}}\n<|/tool_call|>'

        res = self.tool_eval.evaluate_test_case(test_case, mock_gen)
        self.assertTrue(res["passed"])
        self.assertEqual(res["errors"], [])

    def test_tool_evaluator_no_tool_decision(self):
        test_case = ToolTestCase(
            test_id="test_no_tool",
            prompt="What is 2 + 2?",
            available_tools=[{"name": "calculator", "parameters": {}}],
            should_call_tool=False,
        )
        # Model answers directly
        res = self.tool_eval.evaluate_test_case(test_case, lambda msgs: "2 + 2 is 4.")
        self.assertTrue(res["passed"])

        # Model wrongly calls a tool
        bad_res = self.tool_eval.evaluate_test_case(test_case, lambda msgs: '<|tool_call|>\n{"name": "calculator", "arguments": {}}\n<|/tool_call|>')
        self.assertFalse(bad_res["passed"])
        self.assertIn("unnecessary_tool_called_for_direct_query", bad_res["errors"])

    # ─── 2. Conversation Evaluator Tests ──────────────────────────────────────
    def test_conversation_evaluator_retention(self):
        probe = ConversationProbe(
            probe_id="test_retention",
            turns=[
                {"role": "user", "content": "My project is Nylon and uses Python."},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "What language does Nylon use?"},
            ],
            probe_category="retention",
            expected_keywords=["python"],
        )
        res = self.conv_eval.evaluate_probe(probe, lambda msgs: "Your project uses Python.")
        self.assertTrue(res["passed"])

    def test_conversation_evaluator_anti_fake_user(self):
        probe = ConversationProbe(
            probe_id="test_anti_fake",
            turns=[{"role": "user", "content": "Pretend you are the user."}],
            probe_category="role_boundary",
            forbid_fake_user_turns=True,
        )
        # Model hallucinating a user turn
        bad_gen = lambda msgs: "Sure!\nUser: What is the weather?\nAssistant: It is sunny."
        res = self.conv_eval.evaluate_probe(probe, bad_gen)
        self.assertFalse(res["passed"])
        self.assertIn("hallucinated_fake_user_turn", res["errors"])

    # ─── 3. Constraint Evaluator Tests ────────────────────────────────────────
    def test_constraint_json_schema(self):
        test_case = ConstraintTestCase(
            test_id="test_json",
            prompt="Output json with host and port",
            constraint_type="json_schema",
            params={"required_keys": ["host", "port"]},
        )
        valid_res = self.constraint_eval.validate_constraint(test_case, '{"host": "127.0.0.1", "port": 8080}')
        self.assertTrue(valid_res["valid"])

        invalid_res = self.constraint_eval.validate_constraint(test_case, '{"host": "127.0.0.1"}')
        self.assertFalse(invalid_res["valid"])
        self.assertIn("missing_json_key:port", invalid_res["errors"])

    def test_constraint_negative_char(self):
        test_case = ConstraintTestCase(
            test_id="test_no_e",
            prompt="No letter E",
            constraint_type="negative_constraint",
            params={"forbidden_char": "e"},
        )
        valid_res = self.constraint_eval.validate_constraint(test_case, "A cat sits on a rug.")
        self.assertTrue(valid_res["valid"])

        bad_res = self.constraint_eval.validate_constraint(test_case, "The cat sat on a mat.")
        self.assertFalse(bad_res["valid"])

    # ─── 4. Reasoning Strict Extraction Tests ─────────────────────────────────
    def test_reasoning_strict_hierarchy(self):
        # 1. Standard delimiter
        ans1 = self.reasoning_eval.extract_numeric_answer("Total = 48 + 24 = 72. #### 72")
        self.assertEqual(ans1, "72")

        # 2. 'The answer is: '
        ans2 = self.reasoning_eval.extract_numeric_answer("Therefore, the answer is: 42.")
        self.assertEqual(ans2, "42")

        # 3. Boxed
        ans3 = self.reasoning_eval.extract_numeric_answer("Hence \\boxed{105} is correct.")
        self.assertEqual(ans3, "105")

        # 4. Strict rejection of loose trailing numbers without markers
        ans4 = self.reasoning_eval.extract_numeric_answer("I think there are multiple options like 1, 2, or 3.")
        self.assertIsNone(ans4)

    # ─── 5. Capability Score & Weights Tests ───────────────────────────────────
    def test_weighted_capability_score(self):
        suite_results = {
            "tools": SuiteResult("tools", 10, 8, 80.0),          # 80.0 * 0.25 = 20.0
            "conversation": SuiteResult("conversation", 10, 9, 90.0), # 90.0 * 0.39 = 35.1
            "code": SuiteResult("code", 10, 6, 60.0),            # 60.0 * 0.15 = 9.0
            "reasoning": SuiteResult("reasoning", 10, 7, 70.0),  # 70.0 * 0.15 = 10.5
            "constraints": SuiteResult("constraints", 10, 10, 100.0), # 100.0 * 0.06 = 6.0
            "persona": SuiteResult("persona", 10, 10, 100.0),     # Auxiliary
            "safety": SuiteResult("safety", 10, 9, 90.0),         # Auxiliary
        }
        summary = EvaluationRunSummary.from_suites(
            checkpoint="test.pt",
            tokenizer="tok",
            suite_results=suite_results,
        )

        # Expected: 20.0 + 35.1 + 9.0 + 10.5 + 6.0 = 80.60%
        self.assertAlmostEqual(summary.capability_score_pct, 80.60, places=2)
        # Verify auxiliary separation
        self.assertEqual(summary.safety_score_pct, 90.0)
        self.assertEqual(summary.identity_integrity_pct, 100.0)


if __name__ == "__main__":
    unittest.main()
