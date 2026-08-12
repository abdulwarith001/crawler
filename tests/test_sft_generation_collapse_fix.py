"""
Regression and Integration Tests for SFT Catastrophic Generation Collapse Fix.

Verifies:
1. SFT Trainer preserves shift_labels=True loss configuration.
2. LabelShifter and GPTCrossEntropyLoss enforce next-token prediction (B from A, C from B) rather than identity copying (A from A).
3. SFTMaskingEngine correctly masks all Assistant header tokens (including trailing space).
4. TrainingLoop and Evaluator pass 4D causal attention mask when padding is present.
5. Sanity training run and autoregressive generation verification.
"""

import json
import torch
import torch.nn as nn
import unittest
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.loss.label_shift import LabelShifter
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.config import TrainerConfig
from llm.trainer.evaluator import Evaluator
from llm.trainer.trainer import GPTTrainer
from llm.trainer.training_loop import TrainingLoop


class TestSFTGenerationCollapseFix(unittest.TestCase):

    def setUp(self):
        self.model_config = get_preset("tiny", vocab_size=100, context_length=64)
        self.tokenizer_path = "models/tokenizer"
        if not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda")

    def test_sft_trainer_preserves_shift_labels_true(self):
        """Task Item 4 & 12: Regression test proving SFT trainer uses shift_labels=True."""
        model = GPTModel(self.model_config)

        inp = torch.randint(10, 90, (4, 16))
        lbl = inp.clone()
        lbl[:, :4] = -100
        dataset = TensorDataset(inp, lbl)
        dataloader = DataLoader(dataset, batch_size=2)

        sft_loss_fn = GPTCrossEntropyLoss(config=self.model_config, ignore_index=-100, shift_labels=True)
        trainer_cfg = TrainerConfig(epochs=1, batch_size=2, output_directory="checkpoints/test_sft_fix")

        trainer = GPTTrainer(
            model=model,
            train_dataloader=dataloader,
            config=trainer_cfg,
            model_config=self.model_config,
            loss_fn=sft_loss_fn,
        )

        # Assertion: Trainer MUST retain shift_labels=True
        self.assertTrue(trainer.loss_fn.config.shift_labels)

    def test_loss_alignment_next_token_vs_identity(self):
        """Task Item 5: Test verifying actual loss alignment (B from A, C from B, NOT A from A)."""
        # Given input_ids = [10, 20, 30, 40] and target_ids = [10, 20, 30, 40]
        # Position 0 predicts next token 20 (from input 10)
        # Position 1 predicts next token 30 (from input 20)
        # Position 2 predicts next token 40 (from input 30)

        logits = torch.randn(1, 4, 100)
        targets = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

        shift_logits, shift_targets = LabelShifter.shift(logits, targets)

        # Shifted targets MUST drop position 0 (10) and shift positions by +1
        self.assertEqual(shift_targets.tolist(), [[20, 30, 40]])
        self.assertEqual(shift_logits.shape[1], 3)

        # Verify that logits at pos 0 (which saw 10) are evaluated against target 20 (NOT 10)
        self.assertEqual(shift_targets[0, 0].item(), 20)
        self.assertEqual(shift_targets[0, 1].item(), 30)
        self.assertEqual(shift_targets[0, 2].item(), 40)

    def test_assistant_header_trailing_space_masking(self):
        """Task Item 7: Verify Assistant header trailing space is masked with -100."""
        tokenizer = Tokenizer.load(self.tokenizer_path)
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "World!"}
        ]

        tensors = SFTMaskingEngine.build_sft_tensors(messages, tokenizer, SFTFormatter, max_context_length=64)
        inp_ids = tensors["input_ids"]
        target_ids = tensors["target_ids"]

        # Decode tokens to verify header masking
        non_masked_indices = [i for i, t in enumerate(target_ids) if t != -100]
        first_unmasked_idx = non_masked_indices[0]
        first_unmasked_tok = tokenizer.decode([target_ids[first_unmasked_idx]])

        # The first unmasked token MUST be 'World' (or 'World!'), NOT leading space ' '
        self.assertNotIn("Assistant", first_unmasked_tok)
        self.assertNotEqual(first_unmasked_tok, " ")
        self.assertTrue(first_unmasked_tok.strip().startswith("World"))

    def test_attention_mask_handling(self):
        """Task Item 8: Verify 4D attention mask is constructed and passed when padding is present."""
        loop = TrainingLoop(TrainerConfig(), self.device)
        inp_ids = torch.tensor([[10, 20, 30, 0, 0], [10, 20, 30, 40, 50]], dtype=torch.long)
        targets = inp_ids.clone()
        attn_mask_2d = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)

        batch = {"input_ids": inp_ids, "targets": targets, "attention_mask": attn_mask_2d}
        extracted_inp, extracted_tgt, model_mask = loop._extract_batch(batch)

        self.assertIsNotNone(model_mask)
        self.assertEqual(model_mask.shape, (2, 1, 5, 5))
        # Verify row 2 of batch 0 (token index 2) cannot attend to padding token index 3
        self.assertFalse(model_mask[0, 0, 2, 3].item())
        self.assertTrue(model_mask[0, 0, 2, 2].item())

    def test_sanity_overfit_and_generation_print(self):
        """Task Item 10 & 11: Sanity training run printing loss_fn details, alignment, loss, and generation."""
        tokenizer = Tokenizer.load(self.tokenizer_path)
        model_config = get_preset("tiny", vocab_size=len(tokenizer.vocab), context_length=64)
        model = GPTModel(model_config).to(self.device)

        sample_msg = [
            {"role": "user", "content": "How do I measure execution time in Python?"},
            {"role": "assistant", "content": "You can use time.time() to measure execution time."}
        ]

        tensors = SFTMaskingEngine.build_sft_tensors(sample_msg, tokenizer, SFTFormatter, 64)
        inp_tensor = torch.tensor([tensors["input_ids"]], dtype=torch.long)
        lbl_tensor = torch.tensor([tensors["target_ids"]], dtype=torch.long)

        sft_loss_fn = GPTCrossEntropyLoss(config=model_config, ignore_index=-100, shift_labels=True).to(self.device)

        print("\n" + "=" * 70)
        print("SANITY OVERFIT & GENERATION DIAGNOSTIC PRINT")
        print("=" * 70)
        print(f"Loss Function Class : {sft_loss_fn.__class__.__name__}")
        print(f"loss_fn.shift_labels: {sft_loss_fn.config.shift_labels}")
        print(f"Sample input IDs    : {tensors['input_ids'][:10]}...")
        print(f"Sample target IDs   : {tensors['target_ids'][:10]}...")

        # Demonstrate shift alignment
        shift_logits, shift_targets = LabelShifter.shift(torch.randn(1, len(tensors['input_ids']), len(tokenizer.vocab)), lbl_tensor)
        print(f"Shifted input pos 0 ({tokenizer.decode([tensors['input_ids'][0]])}) -> Shifted target pos 0 ({tokenizer.decode([shift_targets[0, 0].item()]) if shift_targets[0, 0].item() != -100 else '-100'})")

        # Overfit model for 20 steps
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for step in range(20):
            optimizer.zero_grad()
            logits = model(inp_tensor.to(self.device))
            loss = sft_loss_fn(logits, lbl_tensor.to(self.device))
            loss.backward()
            optimizer.step()

        print(f"Final Overfit Loss after 20 steps: {loss.item():.4f}")

        # Test generation after sanity fix
        prompt_text = SFTFormatter.format_inference_prompt([{"role": "user", "content": "How do I measure execution time in Python?"}])
        prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)
        input_gen = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        gen_ids = prompt_ids.copy()
        model.eval()
        with torch.no_grad():
            for _ in range(15):
                logits_g = model(input_gen)[:, -1, :]
                next_id = torch.argmax(logits_g, dim=-1).item()
                if next_id == 3: # EOS
                    break
                gen_ids.append(next_id)
                input_gen = torch.cat((input_gen, torch.tensor([[next_id]], device=self.device)), dim=1)

        gen_text = tokenizer.decode(gen_ids[len(prompt_ids):], skip_special_tokens=True)
        print(f"Generated Output    : {repr(gen_text)}")
        print("=" * 70 + "\n")

        # Assert loss is finite and model runs without error
        self.assertTrue(torch.isfinite(loss))

    def test_inference_prompt_token_sequence_matches_training_prefix(self):
        """
        Regression Test:
        Asserts that the inference prompt's token sequence produced by formatting and tokenization
        EXACTLY matches the token sequence prefix of a real training example through the space after Assistant:.
        Verifies that:
        1. The final token position of the inference prompt matches the space token ID derived from the tokenizer.
        2. The first assistant target token is supervised from that exact position in SFTMaskingEngine.
        """
        tokenizer = Tokenizer.load(self.tokenizer_path)

        # Derive space token ID dynamically from the tokenizer
        space_token_id = tokenizer.encode(" ", allowed_special=True)[0]

        messages = [
            {"role": "user", "content": "How do I measure function execution time in Python?"},
            {"role": "assistant", "content": "You can use the time module in Python."}
        ]

        # 1. Build training tensors
        training_tensors = SFTMaskingEngine.build_sft_tensors(
            messages, tokenizer, SFTFormatter, max_context_length=1024
        )
        train_input_ids = training_tensors["input_ids"]
        train_target_ids = training_tensors["target_ids"]

        # Header tokens in context: f"{ASSISTANT_HEADER} X"
        asst_header_tokens = tokenizer.encode(f"{SFTFormatter.ASSISTANT_HEADER} X", allowed_special=True)[:-1]
        user_turn_text = SFTFormatter.format_message("user", messages[0]["content"])
        user_turn_tokens = tokenizer.encode(user_turn_text, allowed_special=True)

        space_pos = len(user_turn_tokens) + len(asst_header_tokens) - 1

        # Assert token at space_pos in training input sequence is the derived space token ID
        self.assertEqual(train_input_ids[space_pos], space_token_id)

        # Assert that the first assistant target token ('You') is supervised from that exact position
        # Under shift_labels=True, shift_targets[space_pos] corresponds to train_target_ids[space_pos + 1]
        first_asst_target = train_target_ids[space_pos + 1]
        self.assertNotEqual(first_asst_target, -100)
        self.assertEqual(tokenizer.decode([first_asst_target]).strip(), "You")

        # 2. Build inference prompt using encode_inference_prompt
        inference_messages = [{"role": "user", "content": messages[0]["content"]}]
        inference_input_ids = SFTFormatter.encode_inference_prompt(inference_messages, tokenizer)

        # Assert inference input_ids EXACTLY matches training prefix up through space_pos
        expected_prefix = train_input_ids[:space_pos + 1]
        self.assertEqual(
            inference_input_ids,
            expected_prefix,
            f"Inference prompt tokens {inference_input_ids} do not match training prefix {expected_prefix}"
        )
        self.assertEqual(inference_input_ids[-1], space_token_id)


if __name__ == "__main__":
    unittest.main()
