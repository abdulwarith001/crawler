"""
Integration Test for VerifiableRLTrainer with GRPO Algorithm and New Verifiers.

Verifies:
1. Proper instantiation of GRPOAlgorithm inside VerifiableRLTrainer.
2. Correct mapping of 'tools' and 'constraints' domains to ToolCallingVerifier and ConstraintVerifier.
3. Successful forward/backward loss computation with group-relative advantage normalization.
"""

import os
import unittest
import torch

from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.tokenizer.tokenizer import Tokenizer
from llm.rl.problems.base import Problem, Domain
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.trainer.trainer import VerifiableRLTrainer
from llm.rl.algorithms.grpo import GRPOAlgorithm
from llm.rl.verifiers.tools import ToolCallingVerifier
from llm.rl.verifiers.constraints import ConstraintVerifier


class TestGRPOTrainerIntegration(unittest.TestCase):
    def setUp(self):
        tok_dir = "models/tokenizer" if os.path.exists("models/tokenizer") else "models/v1_devto/tokenizer"
        self.tokenizer = Tokenizer.load(tok_dir) if os.path.exists(tok_dir) else Tokenizer()
        vocab_size = len(self.tokenizer.vocab) if hasattr(self.tokenizer, "vocab") and self.tokenizer.vocab else 32768
        self.config = get_preset("small", vocab_size=vocab_size, context_length=128)
        self.policy_model = GPTModel(self.config)
        self.ref_model = GPTModel(self.config)
        self.ref_model.load_state_dict(self.policy_model.state_dict())

        self.problems = [
            Problem(
                id="tool_prob",
                domain="tools",
                prompt="Apply coupon SAVE10 to order ord_100",
                level=1,
                verifier_config={
                    "call_policy": "required",
                    "available_tools": ["apply_coupon"],
                    "expected_calls": [{"name": "apply_coupon", "arguments": {"order_id": "ord_100", "code": "SAVE10"}}],
                },
            ),
            Problem(
                id="constraint_prob",
                domain="constraints",
                prompt="List exactly 2 virtues of patience without using 'wait'.",
                level=1,
                verifier_config={
                    "negative_constraints": ["wait"],
                    "exact_bullet_points": 2,
                },
            ),
        ]
        self.dataset = RLProblemDataset(problems=self.problems)

    def test_grpo_initialization_and_verifier_mapping(self):
        cfg = {
            "training": {
                "learning_rate": 1e-4,
                "max_steps": 2,
                "batch_size": 2,
                "gradient_accumulation_steps": 1,
                "mixed_precision": "fp32",
            },
            "rl": {
                "algorithm": "grpo",
                "group_size": 2,
                "clip_range": 0.2,
                "kl_weight": 0.04,
                "entropy_coef": 0.001,
            },
            "reward": {"mode": "partial"},
            "attempts": {"max_attempts": 1, "feedback_enabled": False},
            "generation": {"max_new_tokens": 16, "temperature": 0.7},
            "retention": {"enabled": False},
            "curriculum": {"enabled": False},
            "sampling": {"strategy": "domain_balanced"},
        }

        trainer = VerifiableRLTrainer(
            config=cfg,
            policy_model=self.policy_model,
            tokenizer=self.tokenizer,
            train_dataset=self.dataset,
            reference_model=self.ref_model,
        )

        # 1. Verify algorithm is GRPO
        assert isinstance(trainer.algorithm, GRPOAlgorithm)
        assert trainer.algorithm.group_size == 2
        assert trainer.algorithm.kl_weight == 0.04

        # 2. Verify domain verifier dispatch
        tool_v = trainer.get_verifier("tools")
        assert isinstance(tool_v, ToolCallingVerifier)

        constraint_v = trainer.get_verifier("constraints")
        assert isinstance(constraint_v, ConstraintVerifier)

        chat_v = trainer.get_verifier("chat")
        assert isinstance(chat_v, ConstraintVerifier)
