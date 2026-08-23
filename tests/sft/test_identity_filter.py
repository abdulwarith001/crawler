"""
Unit tests for Strict 3rd-Party AI Identity Scrubber & Leakage Detector.
"""

import pytest
from llm.sft.data.config import QualityConfig
from llm.sft.data.models import SFTSample, SFTMessage
from llm.sft.data.quality.identity_filter import IdentityFilter
from llm.sft.data.quality.quality_engine import QualityEngine


def test_identity_filter_clean_text():
    clean_text = "I am an intelligent assistant trained on programming datasets."
    is_clean, reason = IdentityFilter.check_text(clean_text)
    assert is_clean is True
    assert reason is None


def test_identity_filter_catches_openai_chatgpt():
    bad_text = "As an AI language model trained by OpenAI, I cannot assist with this."
    is_clean, reason = IdentityFilter.check_text(bad_text)
    assert is_clean is False
    assert "trained by openai" in reason.lower() or "openai" in reason.lower()

    bad_text_2 = "I am ChatGPT, a large language model."
    is_clean_2, reason_2 = IdentityFilter.check_text(bad_text_2)
    assert is_clean_2 is False
    assert "chatgpt" in reason_2.lower()


def test_identity_filter_catches_claude_anthropic():
    bad_text = "I am Claude, created by Anthropic to be helpful and harmless."
    is_clean, reason = IdentityFilter.check_text(bad_text)
    assert is_clean is False
    assert "claude" in reason.lower() or "anthropic" in reason.lower()


def test_identity_filter_catches_frontier_labs():
    # DeepSeek
    is_clean_ds, reason_ds = IdentityFilter.check_text("I am DeepSeek, an AI assistant.")
    assert is_clean_ds is False
    assert "deepseek" in reason_ds.lower()

    # Mistral / Mixtral
    is_clean_mis, reason_mis = IdentityFilter.check_text("I am Mistral, trained by Mistral AI.")
    assert is_clean_mis is False
    assert "mistral" in reason_mis.lower()

    # Qwen
    is_clean_qw, reason_qw = IdentityFilter.check_text("I am Qwen, developed by Alibaba Cloud.")
    assert is_clean_qw is False
    assert "qwen" in reason_qw.lower()

    # Perplexity
    is_clean_px, reason_px = IdentityFilter.check_text("I am Perplexity, an AI search engine.")
    assert is_clean_px is False
    assert "perplexity" in reason_px.lower()


def test_identity_filter_catches_knowledge_cutoff():
    bad_text = "My knowledge cutoff is September 2021, so I cannot provide current news."
    is_clean, reason = IdentityFilter.check_text(bad_text)
    assert is_clean is False
    assert "knowledge cutoff" in reason.lower()


def test_quality_engine_rejects_identity_leakage_sample():
    cfg = QualityConfig()
    engine = QualityEngine(cfg)

    # Valid prompt, but assistant leaked 3rd-party identity
    sample = SFTSample.create(
        source_name="open_orca",
        source_id="orca_001",
        pillar="reasoning",
        messages=[
            SFTMessage(role="user", content="Explain recursion."),
            SFTMessage(role="assistant", content="As a large language model trained by OpenAI, recursion is when a function calls itself."),
        ]
    )

    is_valid, reject_reason = engine.evaluate_sample(sample)
    assert is_valid is False
    assert "identity_leakage" in reject_reason
