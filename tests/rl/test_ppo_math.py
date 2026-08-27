"""
Analytical mathematical tests for PPO algorithm.
"""

import math
import unittest
import torch
from llm.rl.algorithms.ppo import PPOAlgorithm


class TestPPOMath(unittest.TestCase):
    def test_ppo_loss_ratio_and_clipping(self):
        # Advantages = [2.0, 2.0]
        # old_logprobs = [-2.0, -2.0]
        # Case 1: new_logprobs = -2.0 -> ratio = 1.0 -> unclipped
        # Case 2: new_logprobs = -0.5 -> ratio = exp(1.5) = 4.4817 > 1 + eps (1.2) -> clipped to 1.2
        # Surrogate 1: min(1.0 * 2.0, 1.0 * 2.0) = 2.0
        # Surrogate 2: min(4.4817 * 2.0, 1.2 * 2.0) = 2.4
        # Policy loss = - mean(2.0, 2.4) = -2.2
        algo = PPOAlgorithm(
            clip_range=0.2,
            entropy_coef=0.0,
            normalize_advantages=False,
        )

        old_logprobs = torch.tensor([-2.0, -2.0], dtype=torch.float32)
        new_logprobs = torch.tensor([-2.0, -0.5], dtype=torch.float32)
        rewards = torch.tensor([2.0, 2.0], dtype=torch.float32)

        out = algo.compute_loss(
            summed_logprobs=new_logprobs,
            rewards=rewards,
            old_logprobs=old_logprobs,
        )

        expected_loss = -2.2
        self.assertAlmostEqual(out.policy_loss.item(), expected_loss, places=4)
        self.assertAlmostEqual(out.metrics["clip_fraction"], 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
