"""
Unit tests for gradient flow, optimizer parameter updates, and reference model immutability.
"""

import os
import unittest
import torch

from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.problems.base import Problem
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.trainer.trainer import VerifiableRLTrainer


class TestGradientFlow(unittest.TestCase):
    def setUp(self):
        tok_dir = "models/tokenizer" if os.path.exists("models/tokenizer") else "models/v1_devto/tokenizer"
        self.tokenizer = Tokenizer.load(tok_dir) if os.path.exists(tok_dir) else Tokenizer()
        vocab_size = len(self.tokenizer.vocab) if hasattr(self.tokenizer, "vocab") and self.tokenizer.vocab else 32768
        self.config = get_preset("small", vocab_size=vocab_size, context_length=128)
        self.policy_model = GPTModel(self.config)
        self.ref_model = GPTModel(self.config)
        self.ref_model.load_state_dict(self.policy_model.state_dict())

        self.problem = Problem(
            id="grad_probe",
            domain="mathematics",
            prompt="Compute 2+2",
            metadata={"ground_truth": "4"},
            verifier_config={"mode": "numeric"},
        )
        self.dataset = RLProblemDataset(problems=[self.problem])

    def test_policy_parameters_change_after_rl_step(self):
        cfg = {
            "training": {
                "learning_rate": 1e-3,
                "max_steps": 1,
                "update_mode": "online",
            },
            "rl": {
                "algorithm": "reinforce",
                "entropy_coef": 0.01,
            },
            "retention": {
                "enabled": False,
            },
            "generation": {
                "max_new_tokens": 16,
            },
        }

        # Snapshot weights before
        policy_params_before = {name: p.clone().detach() for name, p in self.policy_model.named_parameters()}
        ref_params_before = {name: p.clone().detach() for name, p in self.ref_model.named_parameters()}

        trainer = VerifiableRLTrainer(
            config=cfg,
            policy_model=self.policy_model,
            reference_model=self.ref_model,
            tokenizer=self.tokenizer,
            train_dataset=self.dataset,
        )

        results = trainer.train(max_steps=1)
        self.assertEqual(results["global_step"], 1)

        # 1. Policy parameters must have changed
        policy_diff = sum((p.data - policy_params_before[name]).norm(2).item() for name, p in self.policy_model.named_parameters() if p.requires_grad)
        self.assertGreater(policy_diff, 0.0, "Policy model parameters did not update after RL training step!")

        # 2. Reference parameters must be IDENTICAL
        for name, p in self.ref_model.named_parameters():
            diff = (p.data - ref_params_before[name]).norm(2).item()
            self.assertEqual(diff, 0.0, f"Reference model parameter {name} was unexpectedly modified!")


if __name__ == "__main__":
    unittest.main()
