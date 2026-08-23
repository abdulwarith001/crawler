"""
Unit tests for Global Cross-Pillar Deduplication.
"""

from llm.sft.data.config import DedupConfig
from llm.sft.data.dedup.engine import SFTDedupEngine
from llm.sft.data.models import SFTSample, SFTMessage


def test_global_cross_pillar_deduplication():
    engine = SFTDedupEngine(DedupConfig(scope="global"))

    # Sample 1 in Code pillar
    sample_code = SFTSample.create(
        source_name="magicoder",
        source_id="item_001",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="def fibonacci(n): pass"),
            SFTMessage(role="assistant", content="def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)"),
        ]
    )

    is_unique_1, reason_1 = engine.process_sample(sample_code)
    assert is_unique_1 is True
    assert reason_1 == "unique"

    # Sample 2 with SAME content in Reasoning pillar
    sample_reasoning = SFTSample.create(
        source_name="open_orca",
        source_id="orca_999",
        pillar="reasoning",
        messages=[
            SFTMessage(role="user", content="def fibonacci(n): pass"),
            SFTMessage(role="assistant", content="def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)"),
        ]
    )

    is_unique_2, reason_2 = engine.process_sample(sample_reasoning)
    assert is_unique_2 is False
    assert "exact_conversation_duplicate" in reason_2
    assert "code" in reason_2  # Provenance recorded that original was in 'code'
    assert engine.stats.cross_pillar_duplicates_removed == 1
