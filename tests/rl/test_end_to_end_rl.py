"""
End-to-end multi-step VRRL training cycle test.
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
from llm.rl.evaluate.evaluator import VRRLEvaluator


class TestEndToEndVRRL(unittest.TestCase):
    def setUp(self):
        tok_dir = "models/tokenizer" if os.path.exists("models/tokenizer") else "models/v1_devto/tokenizer"
        self.tokenizer = Tokenizer.load(tok_dir) if os.path.exists(tok_dir) else Tokenizer()
        vocab_size = len(self.tokenizer.vocab) if hasattr(self.tokenizer, "vocab") and self.tokenizer.vocab else 32768
        self.config = get_preset("small", vocab_size=vocab_size, context_length=256)
        self.policy_model = GPTModel(self.config)
        self.ref_model = GPTModel(self.config)
        self.ref_model.load_state_dict(self.policy_model.state_dict())

        self.problems = [
            Problem(
                id="e2e_math",
                domain="mathematics",
                prompt="What is 5 + 5?",
                level=1,
                metadata={"ground_truth": "10"},
                verifier_config={"mode": "numeric"},
            ),
            Problem(
                id="e2e_code",
                domain="coding",
                prompt="Write a Python function `add(a, b)` returning sum.",
                level=1,
                metadata={"language": "python", "entry_point": "add", "tests": [{"input": [2, 3], "output": 5}]},
                verifier_config={},
            ),
            Problem(
                id="e2e_algo",
                domain="algorithms",
                prompt="Write a Python function `get_first(lst)` returning first element.",
                level=1,
                metadata={"entry_point": "get_first", "hidden_tests": [{"input": [[10, 20]], "output": 10}]},
                verifier_config={},
            ),
        ]
        self.dataset = RLProblemDataset(problems=self.problems)

    def test_full_vrrl_cycle_and_evaluation(self):
        cfg = {
            "training": {
                "learning_rate": 1e-4,
                "max_steps": 3,
                "update_mode": "online",
                "log_interval": 1,
            },
            "rl": {
                "algorithm": "reinforce",
                "entropy_coef": 0.01,
            },
            "attempts": {
                "max_attempts": 2,
                "feedback_enabled": True,
            },
            "retention": {
                "enabled": True,
                "kl_weight": 0.01,
                "lm_weight": 0.0,
            },
            "curriculum": {
                "enabled": True,
                "strategy": "adaptive",
            },
            "generation": {
                "max_new_tokens": 16,
            },
        }

        trainer = VerifiableRLTrainer(
            config=cfg,
            policy_model=self.policy_model,
            reference_model=self.ref_model,
            tokenizer=self.tokenizer,
            train_dataset=self.dataset,
        )

        results = trainer.train(max_steps=3)
        self.assertEqual(results["global_step"], 3)
        self.assertGreaterEqual(results["total_episodes"], 3)

        # Held-out evaluation
        evaluator = VRRLEvaluator(
            policy_model=self.policy_model,
            tokenizer=self.tokenizer,
            max_attempts=2,
            max_new_tokens=16,
        )
        eval_metrics = evaluator.evaluate_dataset(self.dataset)
        self.assertEqual(eval_metrics.total_problems, 3)
        self.assertGreaterEqual(eval_metrics.average_attempts, 1.0)


if __name__ == "__main__":
    unittest.main()
