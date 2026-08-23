"""
Unit tests for Fluff Filter & Quality Engine.
"""

import pytest
from llm.sft.data.config import QualityConfig
from llm.sft.data.models import SFTSample, SFTMessage
from llm.sft.data.quality.fluff_filter import FluffFilter
from llm.sft.data.quality.quality_engine import QualityEngine


def test_fluff_filter_intro_and_outro():
    raw = "As an AI language model, here is the solution:\n\nUse list comprehension.\n\nI hope this helps! Let me know if you have questions."
    cleaned, modified = FluffFilter.clean_response(raw)
    assert modified is True
    assert "As an AI language model" not in cleaned
    assert "I hope this helps" not in cleaned
    assert "Use list comprehension." in cleaned


def test_fluff_filter_preserves_code():
    code_text = "```python\ndef test():\n    pass\n```"
    cleaned, modified = FluffFilter.clean_response(code_text)
    assert modified is False
    assert cleaned == code_text


def test_quality_engine_accepts_valid_sample():
    cfg = QualityConfig()
    engine = QualityEngine(cfg)
    sample = SFTSample.create(
        source_name="test",
        source_id="1",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="How do I compute factorial in Python?"),
            SFTMessage(role="assistant", content="```python\ndef fact(n):\n    return 1 if n <= 1 else n * fact(n-1)\n```"),
        ]
    )
    is_valid, reason = engine.evaluate_sample(sample)
    assert is_valid is True
    assert reason is None
    assert sample.quality_score >= 0.5


def test_quality_engine_rejects_empty_turn():
    cfg = QualityConfig()
    engine = QualityEngine(cfg)
    sample = SFTSample.create(
        source_name="test",
        source_id="2",
        pillar="conversation",
        messages=[
            SFTMessage(role="user", content="Hello"),
            SFTMessage(role="assistant", content=""),
        ]
    )
    is_valid, reason = engine.evaluate_sample(sample)
    assert is_valid is False
