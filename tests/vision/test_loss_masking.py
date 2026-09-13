"""
Unit tests for Multimodal Loss Masking and Causal Alignment.

Verifies:
1. All 144 visual token positions strictly receive label -100.
2. System prompts and User instructions are masked with -100.
3. CrossEntropyLoss with ignore_index=-100 ignores all visual and prompt tokens,
   computing gradients strictly and exclusively on assistant response tokens.
"""

import pytest
import torch
import torch.nn as nn

from llm.vision.collator import splice_multimodal_labels


def test_splice_multimodal_labels_injects_ignore_index():
    """Verify that splice_multimodal_labels injects -100 across all 144 visual token positions."""
    # Batch size = 2, Text tokens = 30
    # Text labels: 10 prompt tokens (-100), 20 assistant tokens (target IDs 50..69)
    prompt_labels = [-100] * 10
    assistant_labels = list(range(50, 70))
    raw_labels = torch.tensor([prompt_labels + assistant_labels, prompt_labels + assistant_labels], dtype=torch.long)

    # Insert image at token index 5 (inside the prompt)
    num_visual_tokens = 144
    aligned_labels = splice_multimodal_labels(
        text_labels=raw_labels,
        image_insert_indices=[5],
        num_visual_tokens=num_visual_tokens,
        ignore_index=-100,
    )

    # Expected sequence length: 30 text + 144 visual = 174 tokens
    assert aligned_labels.shape == (2, 174)

    # Tokens 0..4: prompt (-100)
    assert (aligned_labels[:, :5] == -100).all()

    # Tokens 5..148: all 144 visual tokens must be strictly -100
    visual_span = aligned_labels[:, 5:149]
    assert visual_span.shape == (2, 144)
    assert (visual_span == -100).all(), "Visual tokens must be masked with -100!"

    # Tokens 149..153: remaining prompt tokens (-100)
    assert (aligned_labels[:, 149:154] == -100).all()

    # Tokens 154..173: assistant response tokens (active target IDs 50..69)
    assert (aligned_labels[:, 154:] == torch.tensor(assistant_labels)).all()


def test_crossentropy_ignores_visual_tokens_completely():
    """Verify that PyTorch CrossEntropyLoss computes zero loss and zero gradients on visual tokens."""
    b, seq_len, vocab_size = 2, 174, 1000
    logits = torch.randn(b, seq_len, vocab_size, requires_grad=True)

    # Create aligned labels: all tokens are -100 EXCEPT the last 10 tokens
    labels = torch.full((b, seq_len), -100, dtype=torch.long)
    labels[:, -10:] = torch.randint(0, vocab_size, (b, 10))

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    loss = loss_fn(logits.view(-1, vocab_size), labels.view(-1))
    loss.backward()

    # Gradients on all masked tokens (0..163, which includes visual tokens) must be exactly zero!
    masked_grads = logits.grad[:, :-10, :]
    assert (masked_grads == 0.0).all(), "Gradients on visual and prompt tokens must be exactly zero!"

    # Gradients on active assistant tokens (-10:) must be non-zero
    active_grads = logits.grad[:, -10:, :]
    assert (active_grads != 0.0).any(), "Gradients on assistant response tokens must be non-zero!"
