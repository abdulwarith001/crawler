"""
Unit tests for SampledKLEstimator, reference model immutability, and LM retention loss.
"""

import unittest
import torch

from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.rl.algorithms.kl import SampledKLEstimator
from llm.rl.algorithms.loss import VRRLLoss
from llm.rl.algorithms.reinforce import REINFORCEAlgorithm


class TestKLAndRetention(unittest.TestCase):
    def setUp(self):
        self.config = get_preset("small", vocab_size=1000, context_length=64)
        self.policy_model = GPTModel(self.config)
        self.ref_model = GPTModel(self.config)
        self.ref_model.load_state_dict(self.policy_model.state_dict())

    def test_reference_model_freeze_guarantee(self):
        estimator = SampledKLEstimator(reference_model=self.ref_model)
        for p in self.ref_model.parameters():
            self.assertFalse(p.requires_grad)

    def test_sampled_kl_zero_for_identical_models(self):
        self.policy_model.eval()
        estimator = SampledKLEstimator(reference_model=self.ref_model)

        input_ids = torch.randint(0, 1000, (1, 16))
        action_mask = torch.ones((1, 16), dtype=torch.float32)

        # Forward through policy
        logits = self.policy_model(input_ids)
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        policy_logprobs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)

        kl_loss, kl_metric = estimator.compute_sampled_kl(
            policy_token_logprobs=policy_logprobs,
            input_ids=input_ids,
            action_mask=action_mask,
        )

        self.assertAlmostEqual(kl_metric, 0.0, places=5)
        self.assertAlmostEqual(kl_loss.item(), 0.0, places=5)

    def test_loss_engine_gradients_do_not_touch_reference(self):
        estimator = SampledKLEstimator(reference_model=self.ref_model)
        algo = REINFORCEAlgorithm()
        loss_fn = VRRLLoss(
            algorithm=algo,
            kl_estimator=estimator,
            kl_weight=0.1,
            lm_weight=0.05,
        )

        input_ids = torch.randint(0, 1000, (2, 16))
        action_mask = torch.ones((2, 16), dtype=torch.float32)
        rewards = torch.tensor([1.0, 0.5])

        logits = self.policy_model(input_ids)
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_logprobs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
        summed_logprobs = token_logprobs.sum(dim=-1)

        loss_out = loss_fn(
            summed_logprobs=summed_logprobs,
            rewards=rewards,
            token_logprobs=token_logprobs,
            input_ids=input_ids,
            action_mask=action_mask,
            retention_batch={"input_ids": input_ids, "labels": input_ids},
            policy_model=self.policy_model,
        )

        loss_out.total_loss.backward()

        # Policy parameters should have gradients
        has_policy_grads = any(p.grad is not None and p.grad.norm().item() > 0 for p in self.policy_model.parameters() if p.requires_grad)
        self.assertTrue(has_policy_grads)

        # Reference parameters must have NO gradients
        for p in self.ref_model.parameters():
            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
