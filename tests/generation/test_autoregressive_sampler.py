"""
Unit tests for Nylon Autoregressive Sampling Engine and Chat Utilities.
"""

from typing import List, Optional
import pytest
import torch
import torch.nn as nn

from llm.generate.sampler import SamplerConfig, generate_completion, generate_stream, resolve_eos_id
from cli.generate.chat import ThoughtStreamFilter, prune_history_to_context


class MockTokenizer:
    """Lightweight mock tokenizer for sampling tests."""
    def __init__(self):
        self.id_to_token = {
            0: "<pad>",
            1: "<unk>",
            2: "<bos>",
            3: "<eos>",
            10: "Hello",
            11: " world",
            12: "!",
            13: "\n",
            14: "User",
            15: ":",
            16: "<thought>",
            17: " step1",
            18: "</thought>",
            19: " answer",
        }
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}
        self.vocab = type("Vocab", (), {"_token_to_id": self.token_to_id, "_special_token_to_id": {"<eos>": 3}})()

    def encode(self, text: str, allowed_special: bool = True) -> List[int]:
        # Return realistic token count based on words and headers
        tokens = [self.token_to_id.get(w, 1) for w in text.split()]
        return tokens or [10]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for tid in ids:
            tok = self.id_to_token.get(tid, "")
            if skip_special_tokens and tok in ("<eos>", "<pad>", "<bos>"):
                continue
            parts.append(tok)
        return "".join(parts)


class ScriptedModel(nn.Module):
    """Mock model that returns a predetermined sequence of logits."""
    def __init__(self, sequence_ids: List[int], vocab_size: int = 30):
        super().__init__()
        self.sequence_ids = sequence_ids
        self.vocab_size = vocab_size
        self.step = 0
        self.model_config = type("Config", (), {"context_length": 256})()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns [1, seq_len, vocab_size]
        logits = torch.full((1, x.size(1), self.vocab_size), -100.0)
        if self.step < len(self.sequence_ids):
            target_id = self.sequence_ids[self.step]
            self.step += 1
        else:
            target_id = 3  # EOS
        logits[0, -1, target_id] = 100.0
        return logits


def test_resolve_eos_id():
    tok = MockTokenizer()
    assert resolve_eos_id(tok) == 3


def test_sampler_greedy_generation():
    tok = MockTokenizer()
    # Script model to emit: "Hello", " world", "!", "<eos>"
    model = ScriptedModel(sequence_ids=[10, 11, 12, 3])
    cfg = SamplerConfig(max_new_tokens=10, temperature=0.0)

    res = generate_completion(model, tok, prompt_ids=[10], config=cfg)
    assert res.finish_reason == "eos"
    assert res.token_ids == [10, 11, 12]
    assert res.text == "Hello world!"


def test_sampler_stop_string_interception():
    tok = MockTokenizer()
    # Script model to emit: "Hello", "\n", "User", ":", " should_be_cut"
    model = ScriptedModel(sequence_ids=[10, 13, 14, 15, 11])
    cfg = SamplerConfig(
        max_new_tokens=10,
        temperature=0.0,
        stop_strings=["\nUser:"],
    )

    res = generate_completion(model, tok, prompt_ids=[10], config=cfg)
    assert res.finish_reason == "stop_string"
    # "\nUser:" must be cleanly intercepted and not present in emitted text
    assert res.text == "Hello"
    assert "\nUser:" not in res.text


def test_thought_stream_filter():
    # Test visible thoughts
    filter_vis = ThoughtStreamFilter(show_thoughts=True)
    filter_vis.process_chunk("<thought>")
    assert filter_vis.in_thought is True
    filter_vis.process_chunk("reasoning")
    filter_vis.process_chunk("</thought>")
    assert filter_vis.in_thought is False

    # Test hidden thoughts
    filter_hid = ThoughtStreamFilter(show_thoughts=False)
    filter_hid.process_chunk("<thought>hidden trace</thought>final answer")
    assert filter_hid.in_thought is False


def test_prune_history_to_context():
    tok = MockTokenizer()
    history = [
        {"role": "system", "content": "You are Nylon."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How is the weather?"},
        {"role": "assistant", "content": "Sunny"},
        {"role": "user", "content": "What about tomorrow?"},
    ]

    # Prune with small budget
    pruned = prune_history_to_context(history, tok, max_allowed_tokens=8)
    assert pruned[0]["role"] == "system"
    assert len(pruned) < len(history)
    # Most recent turn is preserved
    assert pruned[-1]["content"] == "What about tomorrow?"
