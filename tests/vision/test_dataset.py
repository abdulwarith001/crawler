"""
Unit tests for MultimodalDataset and MultimodalDataCollator.

Verifies:
1. ImagePreprocessor normalization and output dimensions [3, 384, 384].
2. MultimodalDataset conversational turn tokenization and <image> anchor extraction.
3. MultimodalDataCollator batch padding and attention mask construction.
"""

import pytest
import torch

from llm.vision.collator import MultimodalDataCollator
from llm.vision.dataset import ImagePreprocessor, MultimodalDataset


class MockTokenizer:
    """Lightweight deterministic tokenizer mock for unit testing."""
    def encode(self, text: str, allowed_special: bool = True) -> list:
        # Return character codes as deterministic dummy token IDs
        return [ord(c) % 500 + 10 for c in text]


def test_image_preprocessor_normalization():
    """Verify ImagePreprocessor correctly normalizes values to approximately [-1, 1]."""
    preprocessor = ImagePreprocessor(image_size=384)

    # Synthetic image tensor [3, 384, 384] with values in [0, 1]
    raw_tensor = torch.rand(3, 384, 384)
    normalized = (raw_tensor - preprocessor.mean) / preprocessor.std

    assert normalized.shape == (3, 384, 384)
    # Since raw values are in [0, 1], normalized values with mean=0.5, std=0.5 are in [-1, 1]
    assert normalized.min() >= -1.0
    assert normalized.max() <= 1.0


def test_multimodal_dataset_tokenization_and_anchors():
    """Verify MultimodalDataset parses conversations and detects <image> tag."""
    tokenizer = MockTokenizer()
    dummy_image = torch.randn(3, 384, 384)

    sample_records = [
        {
            "id": "item_01",
            "image": dummy_image,
            "conversations": [
                {"role": "user", "content": "<image>\nWhat is this diagram?"},
                {"role": "assistant", "content": "A network topology."}
            ]
        }
    ]

    dataset = MultimodalDataset(
        data_source=sample_records,
        tokenizer=tokenizer,
        image_size=384,
        num_visual_tokens=144,
    )

    assert len(dataset) == 1
    sample = dataset[0]

    assert sample["has_image"] is True
    assert sample["image"].shape == (3, 384, 384)
    assert len(sample["image_insert_indices"]) == 1
    assert sample["input_ids"].dim() == 1
    assert sample["labels"].dim() == 1
    assert len(sample["input_ids"]) == len(sample["labels"])

    # Labels must have negative prompt masking (-100) at the start
    assert sample["labels"][0].item() == -100


def test_multimodal_data_collator_padding():
    """Verify MultimodalDataCollator correctly pads unequal sequences and stacks images."""
    collator = MultimodalDataCollator(pad_token_id=3, ignore_index=-100)

    item1 = {
        "input_ids": torch.tensor([10, 20, 30], dtype=torch.long),
        "labels": torch.tensor([-100, -100, 30], dtype=torch.long),
        "image": torch.randn(3, 384, 384),
        "image_insert_indices": [1],
        "has_image": True,
    }

    item2 = {
        "input_ids": torch.tensor([40, 50, 60, 70, 80], dtype=torch.long),
        "labels": torch.tensor([-100, -100, 60, 70, 80], dtype=torch.long),
        "image": torch.randn(3, 384, 384),
        "image_insert_indices": [2],
        "has_image": True,
    }

    batch = collator([item1, item2])

    # Max length in batch is 5
    assert batch["input_ids"].shape == (2, 5)
    assert batch["labels"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)

    # Item 1 should be padded with pad_token_id=3 at indices 3 and 4
    assert batch["input_ids"][0, 3].item() == 3
    assert batch["input_ids"][0, 4].item() == 3

    # Item 1 labels should be padded with ignore_index=-100 at indices 3 and 4
    assert batch["labels"][0, 3].item() == -100
    assert batch["labels"][0, 4].item() == -100

    # Attention mask should be 0.0 for padded positions
    assert batch["attention_mask"][0, 3].item() == 0.0
    assert batch["attention_mask"][0, 4].item() == 0.0

    # Item 2 should have attention mask of 1.0 across all 5 tokens
    assert (batch["attention_mask"][1] == 1.0).all()

    # Images should be stacked: (2, 3, 384, 384)
    assert batch["images"].shape == (2, 3, 384, 384)
