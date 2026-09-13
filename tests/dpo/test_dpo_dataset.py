"""
Unit Tests for DPODataset, Collation, Prompt Loss Masking, and Competitor Identity Scrubbing.
"""

import json
import os
import tempfile
import unittest
import torch

from llm.dpo.data.dataset import DPODataset
from llm.dpo.data.collate import DPODataCollator
from llm.dpo.data.dedup import DPOIdentityFilter, DPODeduplicator
from llm.dpo.data.models import DPOPreferencePair


class MockTokenizer:
    """Mock Tokenizer for isolated unit testing."""
    def __init__(self):
        self.vocab_size = 1000
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, allowed_special: bool = True):
        return [ord(c) % 250 + 2 for c in text]

    def decode(self, ids, skip_special_tokens: bool = False):
        return "".join(chr(i) for i in ids)


class TestDPODataset(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        for i in range(5):
            self.temp_file.write(json.dumps({
                "prompt": f"Write a solution for question {i}.",
                "chosen": f"Here is the optimal code for question {i}.",
                "rejected": f"Wrong answer for {i}.",
            }) + "\n")
        self.temp_file.close()
        self.data_path = self.temp_file.name
        self.tokenizer = MockTokenizer()

    def tearDown(self):
        if os.path.exists(self.data_path):
            os.remove(self.data_path)

    def test_dpo_dataset_loading_and_masking(self):
        dataset = DPODataset(self.data_path, tokenizer=self.tokenizer, max_seq_len=2048)
        self.assertEqual(len(dataset), 5)

        sample = dataset[0]
        chosen_ids = sample["chosen_input_ids"]
        chosen_labels = sample["chosen_labels"]
        rejected_ids = sample["rejected_input_ids"]
        rejected_labels = sample["rejected_labels"]

        self.assertEqual(len(chosen_ids), len(chosen_labels))
        self.assertEqual(len(rejected_ids), len(rejected_labels))

        prompt_len = sum(1 for x in chosen_labels if x == -100)
        self.assertGreater(prompt_len, 0)
        self.assertEqual(chosen_labels[:prompt_len], [-100] * prompt_len)

        response_tokens = chosen_labels[prompt_len:]
        self.assertEqual(response_tokens, chosen_ids[prompt_len:])

    def test_dpo_collator_padding_and_tensors(self):
        dataset = DPODataset(self.data_path, tokenizer=self.tokenizer, max_seq_len=2048)
        collator = DPODataCollator(pad_token_id=0, max_seq_len=2048)

        batch = [dataset[0], dataset[1]]
        batch_tensors = collator(batch)

        self.assertIn("chosen_input_ids", batch_tensors)
        self.assertIn("chosen_labels", batch_tensors)
        self.assertIn("rejected_input_ids", batch_tensors)
        self.assertIn("rejected_labels", batch_tensors)

        chosen_ids = batch_tensors["chosen_input_ids"]
        chosen_labels = batch_tensors["chosen_labels"]

        self.assertEqual(chosen_ids.shape[0], 2)
        self.assertEqual(chosen_labels.shape, chosen_ids.shape)

        pad_mask = (chosen_ids == 0)
        self.assertTrue((chosen_labels[pad_mask] == -100).all())

    def test_identity_filter_scrubs_competitor_claims(self):
        """Verify that DPO identity scrubber detects and drops competitor self-identifications."""
        clean_text = "Here is the binary search function in Python."
        openai_text = "As a language model trained by OpenAI, I cannot assist."
        claude_text = "I am Claude, an AI assistant created by Anthropic."
        meta_text = "I am LLaMA developed by Meta."

        self.assertTrue(DPOIdentityFilter.is_clean(clean_text)[0])
        self.assertFalse(DPOIdentityFilter.is_clean(openai_text)[0])
        self.assertFalse(DPOIdentityFilter.is_clean(claude_text)[0])
        self.assertFalse(DPOIdentityFilter.is_clean(meta_text)[0])

        # Test deduplicator dropping identity leaks
        pairs = [
            DPOPreferencePair(prompt="Hello", chosen="Hello! How can I help?", rejected="Hi"),
            DPOPreferencePair(prompt="Who are you?", chosen="I am ChatGPT created by OpenAI.", rejected="I am bot."),
            DPOPreferencePair(prompt="Who made you?", chosen="I am Claude built by Anthropic.", rejected="I am bot."),
        ]
        deduper = DPODeduplicator(filter_competitor_identity=True)
        clean_pairs, dupes, leaks = deduper.deduplicate(pairs)
        self.assertEqual(len(clean_pairs), 1)
        self.assertEqual(leaks, 2)


if __name__ == "__main__":
    unittest.main()
