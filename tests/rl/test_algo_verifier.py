"""
Unit tests for AlgorithmVerifier (hidden unit test suites and partial reward calculations).
"""

import unittest
from llm.rl.problems.base import Problem
from llm.rl.verifiers.algorithms import AlgorithmVerifier


class TestAlgorithmVerifier(unittest.TestCase):
    def setUp(self):
        self.verifier = AlgorithmVerifier(timeout_seconds=2.0)
        self.problem = Problem(
            id="algo_lis",
            domain="algorithms",
            prompt="Length of longest increasing subsequence",
            metadata={
                "entry_point": "length_of_lis",
                "hidden_tests": [
                    {"input": [[10, 9, 2, 5, 3, 7, 101, 18]], "output": 4},
                    {"input": [[0, 1, 0, 3, 2, 3]], "output": 4},
                    {"input": [[7, 7, 7, 7]], "output": 1},
                    {"input": [[4, 10, 4, 3, 8, 9]], "output": 3},
                ],
            },
        )

    def test_full_pass(self):
        code = """<solution>
def length_of_lis(nums):
    if not nums:
        return 0
    dp = [1] * len(nums)
    for i in range(len(nums)):
        for j in range(i):
            if nums[i] > nums[j]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp)
</solution>"""
        res = self.verifier.verify(self.problem, code)
        self.assertTrue(res.passed)
        self.assertEqual(res.reward, 1.0)
        self.assertEqual(res.test_results["passed_tests"], 4)

    def test_partial_pass(self):
        # Code that only works for constant arrays (passes test 3, fails 1, 2, 4) -> 1/4 = 0.25 reward
        code = """<solution>
def length_of_lis(nums):
    return 1
</solution>"""
        res = self.verifier.verify(self.problem, code)
        self.assertFalse(res.passed)
        self.assertEqual(res.reward, 0.25)
        self.assertEqual(res.test_results["passed_tests"], 1)
        self.assertEqual(res.test_results["total_tests"], 4)


if __name__ == "__main__":
    unittest.main()
