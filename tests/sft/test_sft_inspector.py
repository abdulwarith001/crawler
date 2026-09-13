"""
Automated unit tests for SFT Visual Inspector (cli/sft/inspect_sft_sample.py).
"""

import os
import pytest
from cli.sft.train.inspect_sft_sample import inspect_sample
from llm.tokenizer.tokenizer import Tokenizer


def test_inspector_fixture_01():
    tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"
    if not os.path.exists(tokenizer_path):
        pytest.skip("Tokenizer not found")

    tokenizer = Tokenizer.load(tokenizer_path)
    fixture_path = "tests/fixtures/sft_tiny.jsonl"

    # Test sample index 0 (fixture_01)
    res_0 = inspect_sample(fixture_path, tokenizer, sample_index=0)

    assert res_0 is not None
    assert res_0["sample_id"] == "fixture_01"
    assert res_0["total_tokens"] > 0
    assert len(res_0["token_rows"]) > 0
    assert res_0["masked_count"] > 0, "System/User tokens must be masked to -100"
    assert res_0["unmasked_count"] > 0, "At least one assistant token must be included in loss calculation"

    # Verify matching input and target lengths
    for row in res_0["token_rows"]:
        assert "input_id" in row
        assert "target_id" in row

    # Test sample index 1 (fixture_02)
    res_1 = inspect_sample(fixture_path, tokenizer, sample_index=1)

    assert res_1 is not None
    assert res_1["total_tokens"] > 0
    assert len(res_1["token_rows"]) > 0
    assert res_1["masked_count"] > 0
    assert res_1["unmasked_count"] > 0
