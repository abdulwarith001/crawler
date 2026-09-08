"""
Unit Tests for ToolCallingAdapter and Multi-Turn Tool Loss Masking.
"""

import json
import pytest

from llm.sft.data.adapters.registry import get_adapter
from llm.sft.data.adapters.tools import ToolCallingAdapter
from llm.sft.train.formatting import SFTFormatter
from llm.sft.train.masking import SFTMaskingEngine


class MockTokenizer:
    """Fast deterministic mock tokenizer for testing formatting and masking."""
    def __init__(self):
        self.vocab = {f"tok_{i}": i for i in range(100)}
        self.vocab["Assistant:"] = 10
        self.vocab["Tool:"] = 11
        self.vocab["User:"] = 12
        self.vocab["<eos>"] = 2

    def encode(self, text: str, allowed_special: bool = True):
        # Character-level or whitespace deterministic tokenization
        words = text.strip().split()
        return [hash(w) % 1000 + 100 for w in words]

    def decode(self, ids, skip_special_tokens: bool = False):
        return " ".join(str(i) for i in ids)


class TestToolCallingAdapter:
    """Test suite for tool calling SFT adaptation and token masking."""

    def test_adapter_registration(self):
        """Verify tool_calling adapter is registered in the factory."""
        adapter = get_adapter("tool_calling")
        assert isinstance(adapter, ToolCallingAdapter)
        assert adapter.adapter_name == "tool_calling"

    def test_adapt_record_custom_tools_format(self):
        """Verify adaptation of custom tool calling record with turns and tool roles."""
        adapter = get_adapter("tool_calling")
        record = {
            "id": "test_call_001",
            "scenario_type": "parallel_calls",
            "call_policy": "required",
            "available_tools": ["track_shipment", "get_weather"],
            "turns": [
                {"role": "user", "content": "Track shipment 12345"},
                {"role": "assistant", "content": "<|tool_call|>\n{\"name\": \"track_shipment\", \"arguments\": {\"id\": \"12345\"}}\n<|/tool_call|>"},
                {"role": "tool", "content": "<|tool_response|>\n{\"status\": \"in_transit\"}\n<|/tool_response|>"},
                {"role": "assistant", "content": "Your package is currently in transit."},
            ]
        }

        sample = adapter.adapt_record(record, source_name="custom_tools", pillar="tools")
        assert sample is not None
        assert sample.pillar == "tools"
        assert sample.provenance.source_id == "test_call_001"
        assert "parallel_calls" in sample.capabilities
        assert "policy:required" in sample.capabilities
        assert len(sample.messages) == 4
        assert [m.role for m in sample.messages] == ["user", "assistant", "tool", "assistant"]

    def test_tool_loss_masking(self):
        """Verify that Tool responses and User queries are masked (-100) while Assistant turns are trained."""
        tok = MockTokenizer()
        messages = [
            {"role": "user", "content": "Fetch account balance"},
            {"role": "assistant", "content": "<|tool_call|>{\"name\": \"get_balance\"}<|/tool_call|>"},
            {"role": "tool", "content": "<|tool_response|>{\"balance\": 500}<|/tool_response|>"},
            {"role": "assistant", "content": "Your account balance is $500."},
        ]

        tensors = SFTMaskingEngine.build_sft_tensors(
            messages=messages,
            tokenizer=tok,
            formatter=SFTFormatter,
            max_context_length=1024,
        )

        inp = tensors["input_ids"]
        tgt = tensors["target_ids"]
        attn = tensors["attention_mask"]

        assert len(inp) == len(tgt) == len(attn)
        assert len(inp) > 0
        # Target tokens should have a mix of -100 (masked) and positive token IDs (trained assistant tokens)
        assert any(t == -100 for t in tgt), "User and Tool turns must be masked (-100)"
        assert any(t != -100 for t in tgt), "Assistant tool calls and answers must be unmasked (trained)"
