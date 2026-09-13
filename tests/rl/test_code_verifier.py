"""
Unit tests for CodingVerifier and SandboxExecutor isolation.
"""

import unittest
from llm.rl.problems.base import Problem
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.verifiers.sandbox import SandboxExecutor


class TestCodingVerifier(unittest.TestCase):
    def setUp(self):
        self.sandbox = SandboxExecutor(timeout_seconds=2.0, memory_limit_mb=256)
        self.verifier = CodingVerifier(sandbox=self.sandbox)
        self.problem = Problem(
            id="code_test_1",
            domain="coding",
            prompt="Write a Python function `is_even(n: int) -> bool`.",
            metadata={
                "language": "python",
                "entry_point": "is_even",
                "tests": [
                    {"input": [4], "output": True},
                    {"input": [7], "output": False},
                ],
            },
        )

    def test_extract_code_blocks(self):
        resp1 = "<solution>```python\ndef is_even(n):\n    return n % 2 == 0\n```</solution>"
        code = self.verifier.extract_code(resp1)
        self.assertIn("def is_even", code)
        self.assertNotIn("```", code)

    def test_passing_solution(self):
        resp = "<reasoning>Check parity using modulo</reasoning><solution>\ndef is_even(n):\n    return n % 2 == 0\n</solution>"
        res = self.verifier.verify(self.problem, resp)
        self.assertTrue(res.passed)
        self.assertEqual(res.reward, 1.0)
        self.assertIn("passed successfully", res.feedback)

    def test_failing_solution(self):
        resp = "<solution>\ndef is_even(n):\n    return False\n</solution>"
        res = self.verifier.verify(self.problem, resp)
        self.assertFalse(res.passed)
        self.assertEqual(res.reward, 0.3)
        self.assertIn("Execution failed", res.feedback)

    def test_syntax_error(self):
        resp = "<solution>\ndef is_even(n)\n    return\n</solution>"
        res = self.verifier.verify(self.problem, resp)
        self.assertFalse(res.passed)
        self.assertEqual(res.reward, 0.0)
        self.assertIn("SyntaxError", res.feedback)

    def test_timeout_handling(self):
        resp = "<solution>\ndef is_even(n):\n    while True:\n        pass\n</solution>"
        res = self.verifier.verify(self.problem, resp)
        self.assertFalse(res.passed)
        self.assertEqual(res.reward, 0.1)
        self.assertIn("TimeLimitExceeded", res.feedback)


if __name__ == "__main__":
    unittest.main()
