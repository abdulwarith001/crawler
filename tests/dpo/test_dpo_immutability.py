"""
Unit Tests verifying Reference Model Immutability during DPO Training.
"""

import unittest
from types import SimpleNamespace
import torch

from llm.gpt.model import GPTModel
from llm.config.defaults import get_preset
from llm.dpo.train.trainer import DPOTrainer


class TestDPOImmutability(unittest.TestCase):
    def test_reference_model_weight_immutability(self):
        """Prove reference model weights remain 100% bitwise identical after optimizer updates."""
        device = torch.device("cpu")
        config = get_preset("tiny", vocab_size=500, context_length=128)

        # 1. Initialize policy and reference models
        policy_model = GPTModel(config).to(device)
        reference_model = GPTModel(config).to(device)
        reference_model.load_state_dict(policy_model.state_dict())

        # Snapshot initial reference state dict
        initial_ref_state = {k: v.clone() for k, v in reference_model.state_dict().items()}
        initial_policy_state = {k: v.clone() for k, v in policy_model.state_dict().items()}

        # Create dummy preference inputs
        batch_size = 2
        seq_len = 16
        chosen_ids = torch.randint(2, 500, (batch_size, seq_len))
        chosen_labels = chosen_ids.clone()
        chosen_labels[:, :6] = -100  # mask first 6 tokens as prompt

        rejected_ids = torch.randint(2, 500, (batch_size, seq_len))
        rejected_labels = rejected_ids.clone()
        rejected_labels[:, :6] = -100

        batch = {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_ids,
            "rejected_labels": rejected_labels,
        }

        trainer_cfg = SimpleNamespace(
            beta=0.1,
            learning_rate=0.01,
            min_learning_rate=0.001,
            weight_decay=0.0,
            warmup_steps=0,
            epochs=1,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            context_length=128,
            mixed_precision="no",
            output_dir="tmp/dpo_test",
        )

        # Instantiate mock trainer
        trainer = DPOTrainer(
            config=trainer_cfg,
            policy_model=policy_model,
            reference_model=reference_model,
            tokenizer=None,
            train_dataset=[batch],
            device=device,
        )

        # Execute 3 training steps
        for step in range(3):
            loss_val, metrics, did_step = trainer.train_step(batch, accum_step=step)
            self.assertTrue(did_step)

        # 1. Assert Policy model weights DID change
        policy_changed = False
        for k, v in policy_model.state_dict().items():
            if not torch.equal(v, initial_policy_state[k]):
                policy_changed = True
                break
        self.assertTrue(policy_changed, "Policy model weights should have been updated by optimizer!")

        # 2. Assert Reference model weights are 100% BITWISE IDENTICAL
        for k, v in reference_model.state_dict().items():
            self.assertTrue(torch.equal(v, initial_ref_state[k]), f"Reference weight '{k}' was mutated during DPO!")

        # 3. Assert Reference model parameters have no gradients
        for name, param in reference_model.named_parameters():
            self.assertIsNone(param.grad, f"Reference parameter '{name}' should not have gradients!")
            self.assertFalse(param.requires_grad, f"Reference parameter '{name}' requires_grad must be False!")


if __name__ == "__main__":
    unittest.main()
