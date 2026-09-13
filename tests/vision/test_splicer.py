"""
Unit tests for MultimodalInput abstraction and sequence splicing.

Verifies:
1. MultimodalInput dataclass structure.
2. Single-image and multi-image embedding splicing.
3. Explicit position_ids coordinate alignment.
"""

import pytest
import torch

from llm.vision.splicer import MultimodalInput, splice_multimodal_embeddings


def test_splice_single_image_embeddings():
    """Verify single-image splicing at a specific token position."""
    # Batch size = 2, Text tokens = 20, LLM dim = 2048
    text_embeds = torch.randn(2, 20, 2048)
    # 144 visual tokens
    visual_tokens = torch.randn(2, 144, 2048)

    # Insert image at index 5 (after system prompt)
    spliced, pos_ids = splice_multimodal_embeddings(
        text_embeddings=text_embeds,
        visual_tokens=visual_tokens,
        image_insert_indices=[5],
    )

    # Expected length: 20 text + 144 visual = 164 tokens
    assert spliced.shape == (2, 164, 2048)
    assert pos_ids.shape == (2, 164)

    # Verify positions are monotonically increasing: [0, 1, ..., 163]
    expected_pos = torch.arange(164, dtype=torch.long).unsqueeze(0).expand(2, -1)
    assert torch.equal(pos_ids, expected_pos)

    # Verify prefix content (tokens 0..4) is preserved
    assert torch.equal(spliced[:, :5, :], text_embeds[:, :5, :])
    # Verify visual content (tokens 5..148) matches visual tokens
    assert torch.equal(spliced[:, 5:149, :], visual_tokens)
    # Verify suffix content (tokens 149..163) matches text suffix (tokens 5..19)
    assert torch.equal(spliced[:, 149:, :], text_embeds[:, 5:, :])


def test_splice_multi_image_embeddings():
    """Verify multi-image splicing at distinct token positions."""
    # 2 images, inserted at index 2 and index 10
    text_embeds = torch.randn(1, 15, 128)
    vis_1 = torch.randn(1, 10, 128)
    vis_2 = torch.randn(1, 10, 128)
    visual_tokens = torch.stack([vis_1, vis_2], dim=1)  # (1, 2, 10, 128)

    spliced, pos_ids = splice_multimodal_embeddings(
        text_embeddings=text_embeds,
        visual_tokens=visual_tokens,
        image_insert_indices=[2, 10],
    )

    # 15 text + 10 img1 + 10 img2 = 35 tokens
    assert spliced.shape == (1, 35, 128)
    assert pos_ids.shape == (1, 35)
    assert torch.equal(pos_ids[0], torch.arange(35))


def test_multimodal_input_dataclass():
    """Verify MultimodalInput dataclass instantiation with explicit position coordinates."""
    inp = MultimodalInput(
        input_ids=torch.randint(0, 1000, (2, 30)),
        images=[torch.randn(2, 3, 384, 384)],
        image_spans=[(5, 149)],
        attention_mask=torch.ones(2, 174),
        position_ids=torch.arange(174).unsqueeze(0).expand(2, -1),
    )

    assert inp.input_ids.shape == (2, 30)
    assert len(inp.images) == 1
    assert inp.image_spans == [(5, 149)]
    assert inp.position_ids.shape == (2, 174)
