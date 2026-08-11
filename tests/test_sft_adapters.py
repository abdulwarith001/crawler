"""
Unit tests for Stage 2 SFT Dataset Adapters.
"""

from llm.sft.adapters.codefeedback import CodeFeedbackAdapter
from llm.sft.adapters.metamath import MetaMathAdapter
from llm.sft.adapters.oasst import OASSTAdapter
from llm.sft.adapters.slimorca import SlimOrcaAdapter
from llm.sft.adapters.ultrachat import UltraChatAdapter


def test_ultrachat_adapter():
    adapter = UltraChatAdapter()
    raw = {
        "messages": [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]
    }
    adapted = adapter.adapt(raw)
    assert adapted == [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]


def test_slimorca_adapter():
    adapter = SlimOrcaAdapter()
    raw = {
        "conversations": [
            {"from": "system", "value": "You are a helpful assistant."},
            {"from": "human", "value": "Explain gravity."},
            {"from": "gpt", "value": "Gravity is a natural phenomenon."},
        ]
    }
    adapted = adapter.adapt(raw)
    assert adapted == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain gravity."},
        {"role": "assistant", "content": "Gravity is a natural phenomenon."},
    ]


def test_codefeedback_adapter():
    adapter = CodeFeedbackAdapter()
    raw = {
        "query": "Write a binary search function.",
        "answer": "def binary_search(arr, target): pass",
    }
    adapted = adapter.adapt(raw)
    assert adapted == [
        {"role": "user", "content": "Write a binary search function."},
        {"role": "assistant", "content": "def binary_search(arr, target): pass"},
    ]


def test_oasst_adapter():
    adapter = OASSTAdapter()
    raw = {
        "messages": [
            {"role": "prompter", "text": "What is Linux?"},
            {"role": "assistant", "text": "Linux is an open-source kernel."},
        ]
    }
    adapted = adapter.adapt(raw)
    assert adapted == [
        {"role": "user", "content": "What is Linux?"},
        {"role": "assistant", "content": "Linux is an open-source kernel."},
    ]


def test_metamath_adapter():
    adapter = MetaMathAdapter()
    raw = {
        "question": "What is 15 * 6?",
        "answer": "15 * 6 = 90.",
    }
    adapted = adapter.adapt(raw)
    assert adapted == [
        {"role": "user", "content": "What is 15 * 6?"},
        {"role": "assistant", "content": "15 * 6 = 90."},
    ]
