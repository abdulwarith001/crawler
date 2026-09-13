"""
Unit tests for the Industry-Grade Multi-Process ParallelShardingEngine.
"""

import os
import shutil
import tempfile
import pytest

from llm.data_pipeline import ParallelShardingEngine


def test_parallel_sharding_engine_execution():
    temp_dir = tempfile.mkdtemp()
    output_dir = os.path.join(temp_dir, "shards")

    # Generate mock stream
    def mock_doc_generator(domain: str, count: int):
        for i in range(count):
            yield {
                "text": f"This is an educational training sample document #{i} for domain {domain}. It contains multiple complete sentences with proper punctuation to pass quality filters easily.",
                "metadata": {"doc_id": i, "domain": domain},
            }

    sources = {
        "math_stream": ("math", mock_doc_generator("math", 30)),
        "edu_stream": ("educational", mock_doc_generator("educational", 30)),
    }

    engine = ParallelShardingEngine(
        tokenizer_path="models/v3/tokenizer",
        output_base_dir=output_dir,
        tokens_per_shard=200,
        dtype="uint16",
        split_config={"train": 0.80, "val": 0.10, "test": 0.10},
        enable_dedup=True,
        enable_decontam=False,
        num_workers=2,
        queue_size=50,
        batch_size=10,
    )

    result = engine.run_pipeline(
        sources=sources,
        domain_targets={"math": 10000, "educational": 10000},
    )

    assert result["total_tokens_written"] > 0
    assert result["total_docs_seen"] == 60
    assert len(result["shards"]) > 0

    # Verify shards exist on disk
    for sh in result["shards"]:
        assert os.path.exists(sh["shard_path"])
        assert os.path.getsize(sh["shard_path"]) > 0

    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)
