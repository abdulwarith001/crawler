"""
Unit tests for SFT Chat Formatting and Deterministic Tokenization.
"""

import os
import pytest
from llm.sft.formatting import SFTFormatter, SYSTEM_HEADER, USER_HEADER, ASSISTANT_HEADER, EOS_TOKEN
from llm.tokenizer.tokenizer import Tokenizer


def test_format_single_messages():
    sys_str = SFTFormatter.format_message("system", "You are a helpful AI.")
    assert sys_str == "System: You are a helpful AI.\n\n"

    user_str = SFTFormatter.format_message("user", "Hello world")
    assert user_str == "User: Hello world\n\n"

    asst_str = SFTFormatter.format_message("assistant", "Hi there!")
    assert asst_str == "Assistant: Hi there!<eos>\n\n"


def test_format_conversation_multi_turn():
    msgs = [
        {"role": "system", "content": "You are a helpful programming assistant."},
        {"role": "user", "content": "How do I reverse a string in Python?"},
        {"role": "assistant", "content": "Use text[::-1]."},
    ]
    formatted = SFTFormatter.format_conversation(msgs)
    expected = (
        "System: You are a helpful programming assistant.\n\n"
        "User: How do I reverse a string in Python?\n\n"
        "Assistant: Use text[::-1].<eos>\n\n"
    )
    assert formatted == expected


def test_format_inference_prompt():
    msgs = [
        {"role": "user", "content": "What is 2+2?"},
    ]
    prompt = SFTFormatter.format_inference_prompt(msgs)
    expected = (
        "User: What is 2+2?\n\n"
        "Assistant: "
    )
    assert prompt == expected


def test_deterministic_tokenization():
    tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    if not os.path.exists(tokenizer_path):
        pytest.skip("Tokenizer model directory not found.")

    tokenizer = Tokenizer.load(tokenizer_path)

    msgs = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "Write a TypeScript function to check if a number is prime."},
        {"role": "assistant", "content": "function isPrime(n: number): boolean {\n  if (n <= 1) return false;\n  for (let i = 2; i <= Math.sqrt(n); i++) {\n    if (n % i === 0) return false;\n  }\n  return true;\n}"},
    ]

    formatted_text = SFTFormatter.format_conversation(msgs)

    # Encode twice to prove 100% determinism
    tokens1 = tokenizer.encode(formatted_text, allowed_special=True)
    tokens2 = tokenizer.encode(formatted_text, allowed_special=True)
    assert tokens1 == tokens2

    # Verify EOS token ID (3) is encoded properly at turn boundary
    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)
    assert eos_id in tokens1
