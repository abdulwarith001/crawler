"""
End-to-End Test for SFT Data Pipeline Coordinator.
"""

import json
import os
import tempfile
import pytest

from llm.sft.data.config import SFTDataPipelineConfig, PillarConfig, SourceConfig, QualityConfig, DedupConfig, ContaminationConfig
from llm.sft.data.pipeline import SFTPipelineCoordinator


def test_pipeline_end_to_end_local():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_dir = os.path.join(tmp_dir, "cache")
        curated_dir = os.path.join(tmp_dir, "curated")
        output_dir = os.path.join(tmp_dir, "final")
        src_dir = os.path.join(tmp_dir, "src")
        os.makedirs(src_dir, exist_ok=True)

        # Create dummy source files
        code_file = os.path.join(src_dir, "code.jsonl")
        with open(code_file, "w", encoding="utf-8") as f:
            for i in range(25):
                f.write(json.dumps({
                    "id": f"code_{i}",
                    "instruction": f"How do I write function {i} in Python?",
                    "output": f"```python\ndef func_{i}():\n    return {i}\n```"
                }) + "\n")

        chat_file = os.path.join(src_dir, "chat.jsonl")
        with open(chat_file, "w", encoding="utf-8") as f:
            for i in range(25):
                f.write(json.dumps({
                    "id": f"chat_{i}",
                    "messages": [
                        {"role": "user", "content": f"Hello, how are you {i}?"},
                        {"role": "assistant", "content": f"I am doing well! How can I assist you today with task {i}?"}
                    ]
                }) + "\n")

        cfg = SFTDataPipelineConfig(
            version="1.0.0-test",
            target_examples=30,
            validation_split=0.10,
            seed=42,
            cache_dir=cache_dir,
            curated_dir=curated_dir,
            output_dir=output_dir,
            tokenizer_path="models/v2/tokenizer",
            pillars={
                "code": PillarConfig(name="code", weight=0.50, sources=[
                    SourceConfig(name="local_code", adapter="alpaca", file_path=code_file, format="jsonl", pillar="code")
                ]),
                "conversation": PillarConfig(name="conversation", weight=0.50, sources=[
                    SourceConfig(name="local_chat", adapter="messages", file_path=chat_file, format="jsonl", pillar="conversation")
                ]),
            },
            quality=QualityConfig(),
            dedup=DedupConfig(),
            contamination=ContaminationConfig(enabled=False),
        )

        coordinator = SFTPipelineCoordinator(cfg)
        manifest = coordinator.run_full_pipeline(target_examples=30)

        # Verify exported artifacts exist
        train_jsonl = os.path.join(output_dir, "train.jsonl")
        val_jsonl = os.path.join(output_dir, "validation.jsonl")
        manifest_json = os.path.join(output_dir, "manifest.json")
        card_md = os.path.join(output_dir, "DATASET_CARD.md")

        assert os.path.exists(train_jsonl)
        assert os.path.exists(val_jsonl)
        assert os.path.exists(manifest_json)
        assert os.path.exists(card_md)

        # Verify record counts
        with open(train_jsonl, "r") as f:
            train_count = sum(1 for line in f if line.strip())
        with open(val_jsonl, "r") as f:
            val_count = sum(1 for line in f if line.strip())

        assert train_count + val_count == 30
        assert val_count >= 1
        assert manifest["summary"]["total_retained_samples"] == 30
