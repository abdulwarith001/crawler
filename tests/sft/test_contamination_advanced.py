"""
Unit tests for Advanced Multi-Method Benchmark Contamination & Evaluation Isolation.
"""

import json
import os
import pytest
from llm.sft.data.config import ContaminationConfig, SourceConfig
from llm.sft.data.contamination.detector import ContaminationDetector, EvaluationIsolationError
from llm.sft.data.models import SFTSample, SFTMessage


def test_contamination_multi_method_rejection(tmp_path):
    bench_file = tmp_path / "humaneval_eval.jsonl"
    benchmark_data = [
        {"prompt": "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    \"\"\"\n"},
        {"prompt": "def separate_paren_groups(paren_string: str) -> List[str]:\n    \"\"\" Input to this function is a string containing multiple groups of nested parentheses.\"\"\"\n"},
    ]
    with open(bench_file, "w", encoding="utf-8") as f:
        for b in benchmark_data:
            f.write(json.dumps(b) + "\n")

    cfg = ContaminationConfig(
        enabled=True,
        methods={"exact_hash": True, "normalized_hash": True, "token_sequence": True, "ngram": True},
        ngram_size=13,
        max_ngram_overlap=0.70,
        exclusion_manifests=[str(bench_file)],
    )
    detector = ContaminationDetector(cfg)

    # 1. Test exact benchmark match rejection
    sample_exact = SFTSample.create(
        source_name="magicoder",
        source_id="contam_01",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="def has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    \"\"\"\n"),
            SFTMessage(role="assistant", content="return True"),
        ]
    )
    is_contam, reason = detector.is_contaminated(sample_exact)
    assert is_contam is True
    assert "benchmark" in reason

    # 2. Test clean sample pass
    sample_clean = SFTSample.create(
        source_name="magicoder",
        source_id="clean_01",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="Write a function to compute matrix multiplication using numpy."),
            SFTMessage(role="assistant", content="import numpy as np\ndef matmul(a, b):\n    return np.matmul(a, b)"),
        ]
    )
    is_contam_clean, reason_clean = detector.is_contaminated(sample_clean)
    assert is_contam_clean is False
    assert reason_clean == "clean"


def test_evaluation_source_isolation_hard_failure(tmp_path):
    bench_file = tmp_path / "humaneval_validation.jsonl"
    with open(bench_file, "w") as f:
        f.write('{"prompt": "test"}\n')

    cfg = ContaminationConfig(
        enabled=True,
        exclusion_manifests=[str(bench_file)],
    )
    detector = ContaminationDetector(cfg)

    # Attempting to supply an evaluation source as training source must fail closed
    bad_source = SourceConfig(
        name="humaneval",
        file_path=str(bench_file),
    )

    with pytest.raises(EvaluationIsolationError, match="CRITICAL ISOLATION BREACH"):
        detector.validate_evaluation_isolation([bad_source])
