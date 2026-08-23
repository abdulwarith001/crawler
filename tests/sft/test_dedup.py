"""
Unit tests for Exact and MinHash Deduplication Engines.
"""

import pytest
from llm.sft.data.config import DedupConfig
from llm.sft.data.models import SFTSample, SFTMessage
from llm.sft.data.dedup.engine import SFTDedupEngine


def _make_sample(sample_id: str, prompt: str, response: str) -> SFTSample:
    return SFTSample.create(
        source_name="test",
        source_id=sample_id,
        pillar="code",
        messages=[
            SFTMessage(role="user", content=prompt),
            SFTMessage(role="assistant", content=response),
        ]
    )


def test_exact_conversation_dedup():
    engine = SFTDedupEngine(DedupConfig(exact_conversation=True, exact_prompt=False, near_duplicate_minhash=False))
    s1 = _make_sample("1", "What is React?", "React is a UI library.")
    s2 = _make_sample("2", "What is React?", "React is a UI library.")

    is_unique1, _ = engine.process_sample(s1)
    is_unique2, reason2 = engine.process_sample(s2)

    assert is_unique1 is True
    assert is_unique2 is False
    assert "exact_conversation_duplicate" in reason2


def test_near_duplicate_minhash():
    engine = SFTDedupEngine(DedupConfig(exact_conversation=False, exact_prompt=False, near_duplicate_minhash=True, jaccard_threshold=0.75))
    s1 = _make_sample("1", "How do I reverse a linked list in Python step by step?", "To reverse a linked list in Python, you iteratively update next pointers.")
    s2 = _make_sample("2", "How do I reverse a linked list in Python step by step quickly?", "To reverse a linked list in Python, you iteratively update next pointers.")

    is_unique1, _ = engine.process_sample(s1)
    is_unique2, reason2 = engine.process_sample(s2)

    assert is_unique1 is True
    assert is_unique2 is False
    assert reason2 == "near_duplicate_minhash"
