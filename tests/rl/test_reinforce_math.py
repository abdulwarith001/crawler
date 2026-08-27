"""
Analytical mathematical tests for REINFORCE algorithm.
"""

import unittest
import torch
from llm.rl.algorithms.reinforce import REINFORCEAlgorithm


class TestREINFORCEMath(unittest.TestCase):
    def test_analytical_reinforce_loss_no_baseline(self):
        # 2 trajectories:
        # logpi_1 = -2.0, reward_1 = 1.0
        # logpi_2 = -3.0, reward_2 = 0.0
        # Policy loss = - (1/2) * (1.0 * -2.0 + 0.0 * -3.0) = - (1/2) * (-2.0) = 1.0
        algo = REINFORCEAlgorithm(
            entropy_coef=0.0,
            normalize_advantages=False,
            use_running_baseline=False,
        )

        summed_logprobs = torch.tensor([-2.0, -3.0], dtype=torch.float32)
        rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

        out = algo.compute_loss(summed_logprobs, rewards)
        expected_loss = 1.0
        self.assertAlmostEqual(out.policy_loss.item(), expected_loss, places=5)
        self.assertAlmostEqual(out.total_loss.item(), expected_loss, places=5)

    def test_reinforce_entropy_bonus(self):
        algo = REINFORCEAlgorithm(
            entropy_coef=0.1,
            normalize_advantages=False,
            use_running_baseline=False,
        )

        summed_logprobs = torch.tensor([-2.0], dtype=torch.float32)
        rewards = torch.tensor([1.0], dtype=torch.float32)
        entropy = torch.tensor([0.5], dtype=torch.float32)

        out = algo.compute_loss(summed_logprobs, rewards, entropy=entropy)
        # policy_loss = - (1.0 * -2.0) = 2.0
        # entropy_loss = -0.1 * 0.5 = -0.05
        # total_loss = 1.95
        self.assertAlmostEqual(out.policy_loss.item(), 2.0, places=5)
        self.assertAlmostEqual(out.total_loss.item(), 1.95, places=5)


if __name__ == "__main__":
    unittest.main()
