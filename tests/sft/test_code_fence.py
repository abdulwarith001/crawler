"""
Unit tests for Markdown Code Fence Validator & Repair Engine.
"""

import pytest
from llm.sft.data.validation.code_fence import CodeFenceValidator


def test_balanced_code_fences():
    text = "Here is the code:\n```python\ndef hello():\n    print('hi')\n```\nDone."
    valid, res, repaired = CodeFenceValidator.validate_and_repair(text)
    assert valid is True
    assert repaired is False
    assert res == text


def test_unclosed_trailing_fence_repair():
    text = "Here is the code:\n```python\ndef add(a, b):\n    return a + b"
    valid, res, repaired = CodeFenceValidator.validate_and_repair(text)
    assert valid is True
    assert repaired is True
    assert res.endswith("```")


def test_multiple_balanced_fences():
    text = "Block 1:\n```python\nx = 1\n```\nBlock 2:\n```typescript\nconst y = 2;\n```"
    valid, res, repaired = CodeFenceValidator.validate_and_repair(text)
    assert valid is True
    assert repaired is False


def test_no_fences():
    text = "Just plain text response with no backticks."
    valid, res, repaired = CodeFenceValidator.validate_and_repair(text)
    assert valid is True
    assert repaired is False
    assert res == text
