"""
Unit tests for MathVerifier (numerical, fractional, and symbolic equivalence).
"""

import unittest
from llm.rl.problems.base import Problem
from llm.rl.verifiers.math import MathVerifier


class TestMathVerifier(unittest.TestCase):
    def setUp(self):
        self.verifier = MathVerifier()

    def test_extract_answer_formats(self):
        # 1. <solution> tag
        resp1 = "<reasoning>Thinking step by step</reasoning><solution>42</solution>"
        self.assertEqual(self.verifier.extract_answer(resp1), "42")

        # 2. \boxed{}
        resp2 = "Therefore the final result is \\boxed{175}."
        self.assertEqual(self.verifier.extract_answer(resp2), "175")

        # 3. GSM8K ####
        resp3 = "Total apples: 10 + 5. #### 15"
        self.assertEqual(self.verifier.extract_answer(resp3), "15")

        # 4. is / =
        resp4 = "Hence the answer is 3.14159"
        self.assertEqual(self.verifier.extract_answer(resp4), "3.14159")

    def test_integer_and_float_numerical_verification(self):
        p = Problem(
            id="m_num",
            domain="mathematics",
            prompt="Compute 14 * 15 - 35",
            metadata={"ground_truth": "175"},
            verifier_config={"mode": "numeric", "tolerance": 1e-4},
        )
        res_pass = self.verifier.verify(p, "<solution>175.00001</solution>")
        self.assertTrue(res_pass.passed)
        self.assertEqual(res_pass.reward, 1.0)

        res_fail = self.verifier.verify(p, "<solution>180</solution>")
        self.assertFalse(res_fail.passed)
        self.assertEqual(res_fail.reward, 0.0)

    def test_fraction_verification(self):
        p = Problem(
            id="m_frac",
            domain="mathematics",
            prompt="Compute 1/4 + 2/3",
            metadata={"ground_truth": "11/12"},
            verifier_config={"mode": "numeric"},
        )
        res = self.verifier.verify(p, "<solution>11/12</solution>")
        self.assertTrue(res.passed)

        # Decimal equivalent of 11/12 ~= 0.91666666
        res_dec = self.verifier.verify(p, "<solution>0.916666666</solution>")
        self.assertTrue(res_dec.passed)

    def test_symbolic_algebraic_equivalence(self):
        p = Problem(
            id="m_sym",
            domain="mathematics",
            prompt="Expand (x+2)*(x-3)",
            metadata={"ground_truth": "x**2 - x - 6"},
            verifier_config={"mode": "symbolic"},
        )
        # Permuted terms: -6 - x + x^2
        res = self.verifier.verify(p, "<solution>-6 - x + x**2</solution>")
        self.assertTrue(res.passed)
        self.assertEqual(res.reward, 1.0)


if __name__ == "__main__":
    unittest.main()
