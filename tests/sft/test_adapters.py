"""
Unit tests for Generic SFT Source Adapters (Alpaca, ShareGPT, Messages).
"""

import pytest
from llm.sft.data.adapters.alpaca import AlpacaAdapter
from llm.sft.data.adapters.sharegpt import ShareGPTAdapter
from llm.sft.data.adapters.messages import MessagesAdapter
from llm.sft.data.adapters.registry import get_adapter


def test_alpaca_adapter_basic():
    adapter = AlpacaAdapter()
    raw = {
        "instruction": "Write a quicksort algorithm in Python.",
        "input": "",
        "output": "```python\ndef quicksort(arr):\n    ...\n```",
        "id": "alpaca_001",
    }
    sample = adapter.adapt_record(raw, source_name="code_alpaca", pillar="code")
    assert sample is not None
    assert len(sample.messages) == 2
    assert sample.messages[0].role == "user"
    assert "quicksort" in sample.messages[0].content
    assert sample.messages[1].role == "assistant"
    assert sample.pillar == "code"


def test_alpaca_adapter_with_input_and_system():
    adapter = AlpacaAdapter()
    raw = {
        "instruction": "Summarize the text.",
        "input": "Large language models are trained on text corpora.",
        "output": "LLMs learn from text.",
        "system_prompt": "You are a concise summarizer.",
        "id": "alpaca_002",
    }
    sample = adapter.adapt_record(raw, source_name="open_orca", pillar="reasoning")
    assert sample is not None
    assert len(sample.messages) == 3
    assert sample.messages[0].role == "system"
    assert sample.messages[1].role == "user"
    assert "### Input:" in sample.messages[1].content
    assert sample.messages[2].role == "assistant"


def test_sharegpt_adapter_multi_turn():
    adapter = ShareGPTAdapter()
    raw = {
        "id": "sgpt_001",
        "conversations": [
            {"from": "human", "value": "What is Python?"},
            {"from": "gpt", "value": "Python is a programming language."},
            {"from": "human", "value": "Is it typed?"},
            {"from": "gpt", "value": "It is dynamically typed with optional type hints."},
        ]
    }
    sample = adapter.adapt_record(raw, source_name="sharegpt", pillar="conversation")
    assert sample is not None
    assert len(sample.messages) == 4
    assert sample.messages[0].role == "user"
    assert sample.messages[1].role == "assistant"
    assert sample.messages[2].role == "user"
    assert sample.messages[3].role == "assistant"


def test_messages_adapter_ultrachat():
    adapter = MessagesAdapter()
    raw = {
        "id": "uc_001",
        "messages": [
            {"role": "user", "content": "How do rockets work?"},
            {"role": "assistant", "content": "Rockets work on Newton's third law of motion."},
        ]
    }
    sample = adapter.adapt_record(raw, source_name="ultrachat", pillar="conversation")
    assert sample is not None
    assert len(sample.messages) == 2
    assert sample.messages[0].role == "user"
    assert sample.messages[1].role == "assistant"


def test_adapter_registry():
    a1 = get_adapter("alpaca")
    assert isinstance(a1, AlpacaAdapter)
    a2 = get_adapter("sharegpt")
    assert isinstance(a2, ShareGPTAdapter)
    a3 = get_adapter("messages")
    assert isinstance(a3, MessagesAdapter)
