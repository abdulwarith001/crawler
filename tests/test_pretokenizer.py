"""
Unit tests for Pretokenization engine.
"""

import pytest
from llm.tokenizer.pretokenizer import RegexPretokenizer


def test_zero_loss_reconstruction():
    pretokenizer = RegexPretokenizer()
    sample_text = (
        "def add(x: int, y: float = 3.14) -> float:\n"
        "    # Check https://docs.python.org for info!\n"
        "    if x != 0 and y >= 1.0:\n"
        "        return x + y  # don't fail\n"
    )
    tokens = pretokenizer.pre_tokenize(sample_text)
    reconstructed = "".join(tokens)
    assert reconstructed == sample_text


def test_url_tokenization():
    pretokenizer = RegexPretokenizer()
    text = "Visit https://dev.to/author/post-123 for details."
    tokens = pretokenizer.pre_tokenize(text)
    assert "https://dev.to/author/post-123" in tokens


def test_contractions():
    pretokenizer = RegexPretokenizer()
    text = "They're going to check user's code, aren't they?"
    tokens = pretokenizer.pre_tokenize(text)
    assert "'re" in tokens or "They're" in tokens or "'s" in tokens or "'t" in tokens


def test_code_operators_and_brackets():
    pretokenizer = RegexPretokenizer()
    text = "if (a == b && c != d) { return x -> y; }"
    tokens = pretokenizer.pre_tokenize(text)
    assert "==" in tokens
    assert "&&" in tokens
    assert "!=" in tokens
    assert "->" in tokens
    assert "(" in tokens
    assert "{" in tokens


def test_numbers_tokenization():
    pretokenizer = RegexPretokenizer()
    text = "The values are 42, 3.14159, and 100."
    tokens = pretokenizer.pre_tokenize(text)
    assert "42" in tokens
    assert "3.14159" in tokens
    assert "100" in tokens


def test_empty_string():
    pretokenizer = RegexPretokenizer()
    assert pretokenizer.pre_tokenize("") == []
