"""
Unit tests for VerifiableRLPolicy, token alignment, action masks, logprobs, and entropy.
"""

import os
import unittest
import torch
import torch.nn.functional as F

from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.policy.policy_wrapper import VerifiableRLPolicy


class TestPolicyAndMasks(unittest.TestCase):
    def setUp(self):
        tok_dir = "models/tokenizer" if os.path.exists("models/tokenizer") else "models/v1_devto/tokenizer"
        self.tokenizer = Tokenizer.load(tok_dir) if os.path.exists(tok_dir) else Tokenizer()
        vocab_size = len(self.tokenizer.vocab) if hasattr(self.tokenizer, "vocab") and self.tokenizer.vocab else 32768
        self.config = get_preset("small", vocab_size=vocab_size, context_length=256)
        self.model = GPTModel(self.config)
        self.policy = VerifiableRLPolicy(model=self.model, tokenizer=self.tokenizer)

    def test_prompt_formatting_and_parsing(self):
        initial = self.policy.format_initial_prompt("Solve 2+2")
        self.assertIn("<problem>\nSolve 2+2\n</problem>", initial)
        self.assertIn("<reasoning>", initial)

        retry = self.policy.format_retry_prompt("Solve 2+2", "3", "Incorrect answer")
        self.assertIn("<previous_attempt>\n3\n</previous_attempt>", retry)
        self.assertIn("<feedback>\nIncorrect answer\n</feedback>", retry)

        text = "<reasoning>Think hard</reasoning><solution>4</solution>"
        r, s = self.policy.parse_reasoning_and_solution(text)
        self.assertEqual(r, "Think hard")
        self.assertEqual(s, "4")

    def test_logprob_computation_and_mask_alignment(self):
        # Sequence: [10, 20, 30, 40]
        # Action mask: [0, 0, 1, 1] -> action tokens are index 2 and 3
        # Shifted:
        # labels: [20, 30, 40]
        # shifted_mask: [0, 1, 1]
        input_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
        action_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32)

        token_logprobs, summed_logprobs, mean_entropy = self.policy.compute_logprobs_and_entropy(
            input_ids=input_ids,
            action_mask=action_mask,
        )

        self.assertEqual(token_logprobs.shape, (1, 3))
        self.assertEqual(summed_logprobs.shape, (1,))
        self.assertEqual(mean_entropy.shape, (1,))

        # Verify that summed_logprobs only includes shifted positions where mask is 1 (pos 1 and 2)
        expected_sum = token_logprobs[0, 1] + token_logprobs[0, 2]
        self.assertAlmostEqual(summed_logprobs[0].item(), expected_sum.item(), places=5)


if __name__ == "__main__":
    unittest.main()
