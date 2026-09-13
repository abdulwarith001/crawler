"""
Unit Tests for Direct Preference Optimization (DPO) Loss Module.
"""

import math
import unittest
import torch
import torch.nn.functional as F

from llm.dpo.loss.dpo_loss import DPOLoss


class TestDPOLoss(unittest.TestCase):
    def test_dpo_loss_equal_logprobs(self):
        """When policy and reference have identical log-probs, DPO loss must equal ln(2) ~= 0.6931."""
        dpo = DPOLoss(beta=0.1)
        
        pol_chosen = torch.tensor([-2.0, -3.0, -1.5, -4.0])
        pol_rejected = torch.tensor([-2.0, -3.0, -1.5, -4.0])
        ref_chosen = torch.tensor([-2.0, -3.0, -1.5, -4.0])
        ref_rejected = torch.tensor([-2.0, -3.0, -1.5, -4.0])

        loss, metrics = dpo(pol_chosen, pol_rejected, ref_chosen, ref_rejected)
        
        expected_loss = math.log(2.0)
        self.assertAlmostEqual(loss.item(), expected_loss, places=4)
        self.assertAlmostEqual(metrics["reward_margin"].item(), 0.0, places=4)
        self.assertEqual(metrics["accuracy"].item(), 0.0)

    def test_dpo_loss_perfect_separation(self):
        """When policy strongly prefers chosen over reference, loss approaches 0."""
        dpo = DPOLoss(beta=1.0)
        
        pol_chosen = torch.tensor([0.0, 0.0])
        pol_rejected = torch.tensor([-50.0, -50.0])
        ref_chosen = torch.tensor([-10.0, -10.0])
        ref_rejected = torch.tensor([-10.0, -10.0])

        loss, metrics = dpo(pol_chosen, pol_rejected, ref_chosen, ref_rejected)
        
        self.assertLess(loss.item(), 1e-4)
        self.assertGreater(metrics["reward_margin"].item(), 40.0)
        self.assertEqual(metrics["accuracy"].item(), 1.0)

    def test_dpo_loss_inverted_preference(self):
        """When policy incorrectly favors rejected, loss is high and accuracy is 0."""
        dpo = DPOLoss(beta=1.0)
        
        pol_chosen = torch.tensor([-50.0, -50.0])
        pol_rejected = torch.tensor([0.0, 0.0])
        ref_chosen = torch.tensor([-10.0, -10.0])
        ref_rejected = torch.tensor([-10.0, -10.0])

        loss, metrics = dpo(pol_chosen, pol_rejected, ref_chosen, ref_rejected)
        
        self.assertGreater(loss.item(), 40.0)
        self.assertLess(metrics["reward_margin"].item(), -40.0)
        self.assertEqual(metrics["accuracy"].item(), 0.0)

    def test_dpo_get_batch_logps_masking(self):
        """Verify that get_batch_logps ignores prompt/pad positions with label -100."""
        batch_size = 2
        seq_len = 5
        vocab_size = 10

        torch.manual_seed(42)
        logits = torch.randn(batch_size, seq_len, vocab_size)

        labels = torch.tensor([
            [-100, -100, 3, 5, 8],
            [-100, -100, 1, 4, -100],
        ])

        logps = DPOLoss.get_batch_logps(logits, labels, length_normalization=False)
        self.assertEqual(logps.shape, (2,))

        shift_logits = logits[0, :-1, :]
        shift_log_softmax = F.log_softmax(shift_logits, dim=-1)
        expected_0 = (
            shift_log_softmax[1, 3] +
            shift_log_softmax[2, 5] +
            shift_log_softmax[3, 8]
        )

        self.assertAlmostEqual(logps[0].item(), expected_0.item(), places=5)

    def test_dpo_loss_gradient_flow(self):
        """Verify gradients flow to policy inputs and do not affect reference inputs."""
        dpo = DPOLoss(beta=0.1)

        pol_chosen = torch.tensor([-2.0, -1.0], requires_grad=True)
        pol_rejected = torch.tensor([-1.5, -2.5], requires_grad=True)
        ref_chosen = torch.tensor([-2.0, -1.0])
        ref_rejected = torch.tensor([-2.0, -1.0])

        loss, _ = dpo(pol_chosen, pol_rejected, ref_chosen, ref_rejected)
        loss.backward()

        self.assertIsNotNone(pol_chosen.grad)
        self.assertIsNotNone(pol_rejected.grad)
        self.assertTrue((pol_chosen.grad < 0).all())
        self.assertTrue((pol_rejected.grad > 0).all())


if __name__ == "__main__":
    unittest.main()
