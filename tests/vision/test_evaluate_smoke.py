"""
Unit and integration smoke tests for the Nylon Vision Benchmark Evaluation Harness.

Verifies:
1. Exact match, relaxed numeric tolerance, and POPE metric computations.
2. evaluate_benchmark execution on benchmark samples.
"""

import json
import os
import pytest
import torch

from cli.vision.evaluate import (
    compute_exact_match,
    compute_pope_metrics,
    compute_relaxed_accuracy,
    evaluate_benchmark,
    normalize_answer,
)
from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.vision.dataset import ImagePreprocessor
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.projector import VisionProjector


def test_metric_computations():
    """Verify evaluation metric calculations."""
    # Exact Match
    assert compute_exact_match("The revenue was $50M.", "revenue was 50M") == 1.0
    assert compute_exact_match("cat", "dog") == 0.0

    # Relaxed Accuracy (ChartQA tolerance: 5%)
    assert compute_relaxed_accuracy("42.0", "42.5") == 1.0  # (0.5 / 42.5) = 1.1% <= 5%
    assert compute_relaxed_accuracy("50.0", "40.0") == 0.0  # (10 / 40) = 25% > 5%

    # POPE Metrics
    preds = ["yes", "no", "yes", "no"]
    golds = ["yes", "no", "no", "no"]
    metrics = compute_pope_metrics(preds, golds)
    assert metrics["accuracy"] == 75.0
    assert metrics["precision"] == 50.0
    assert metrics["recall"] == 100.0


def test_evaluate_benchmark_smoke():
    """Verify benchmark evaluation harness execution."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    config = get_preset("small")
    model = GPTModel(config).to(device)
    encoder = VisionEncoderWrapper(image_size=384, patch_size=16, vision_dim=768).to(device)
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=config.embedding_dim).to(device)
    preprocessor = ImagePreprocessor(image_size=384)

    class MockTokenizer:
        vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "user": 4, "assistant": 5}
        def encode(self, s, **kw): return [1, 4, 10, 2, 1, 5]
        def decode(self, ids, **kw): return "42.5"

    samples = [
        {"question": "What is the peak value?", "answer": "42.5", "image": None},
        {"question": "What is the lowest value?", "answer": "10.0", "image": None},
    ]

    results = evaluate_benchmark(
        benchmark_name="chartqa",
        model=model,
        encoder=encoder,
        projector=projector,
        preprocessor=preprocessor,
        tokenizer=MockTokenizer(),  # type: ignore[arg-type]
        samples=samples,
        device=device,
    )

    assert "relaxed_accuracy" in results
    assert "exact_match" in results
    assert results["total_evaluated"] == 2


def test_evaluate_conversations_format():
    """Verify benchmark evaluation works seamlessly on standard Nylon conversations format."""
    device = torch.device("cpu")
    config = get_preset("small")
    model = GPTModel(config).to(device)
    encoder = VisionEncoderWrapper(image_size=384, patch_size=16, vision_dim=768).to(device)
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=config.embedding_dim).to(device)
    preprocessor = ImagePreprocessor(image_size=384)

    class MockTokenizer:
        vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "user": 4, "assistant": 5}
        def encode(self, s, **kw): return [1, 4, 10, 2, 1, 5]
        def decode(self, ids, **kw): return "42.5"

    samples = [
        {
            "id": "sample_001",
            "image": None,
            "conversations": [
                {"from": "human", "value": "<image>\nWhat is the peak value shown?"},
                {"from": "gpt", "value": "42.5"},
            ],
        }
    ]

    results = evaluate_benchmark(
        benchmark_name="chartqa",
        model=model,
        encoder=encoder,
        projector=projector,
        preprocessor=preprocessor,
        tokenizer=MockTokenizer(),  # type: ignore[arg-type]
        samples=samples,
        device=device,
    )

    assert results["exact_match"] == 100.0
    assert results["total_evaluated"] == 1


def test_evaluate_zero_fallback(tmp_path):
    """Verify that evaluate.py fails fast when missing checkpoint, test file, or embedded config."""
    import sys
    from unittest.mock import patch
    from cli.vision.evaluate import main

    # 1. Missing test file should raise FileNotFoundError immediately
    test_args = ["evaluate.py", "--test-file", "nonexistent/test.jsonl", "--checkpoint", "nonexistent.pt"]
    with patch.object(sys, "argv", test_args):
        with pytest.raises(FileNotFoundError):
            main()

    # 2. Checkpoint lacking model_config should raise KeyError immediately
    dummy_test_file = tmp_path / "test.jsonl"
    dummy_test_file.write_text('{"question": "test?", "answer": "yes", "image": None}\n')
    dummy_ckpt = tmp_path / "no_config.pt"
    torch.save({"model_state_dict": {}}, str(dummy_ckpt))

    bad_ckpt_args = [
        "evaluate.py",
        "--test-file", str(dummy_test_file),
        "--checkpoint", str(dummy_ckpt),
        "--tokenizer-dir", "models/v3/tokenizer",
    ]
    with patch.object(sys, "argv", bad_ckpt_args):
        with pytest.raises(KeyError, match="does not contain embedded 'model_config'"):
            main()


def test_evaluate_with_lora_and_dpo_checkpoint(tmp_path):
    """Verify that evaluate.py loads and fuses LoRA adapters and supports DPO projector alias."""
    import sys
    from unittest.mock import patch
    from cli.vision.evaluate import main
    from llm.vision.lora import apply_lora_to_model

    config = get_preset("small")
    model = GPTModel(config)
    apply_lora_to_model(model, rank=8)
    lora_weights = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=config.embedding_dim)

    dummy_test_file = tmp_path / "test.jsonl"
    dummy_test_file.write_text('{"question": "What is 2+2?", "answer": "4", "image": null}\n')
    dummy_output_json = tmp_path / "results.json"

    ckpt_path = tmp_path / "dpo_checkpoint.pt"
    torch.save({
        "model_config": config.to_dict(),
        "policy_projector_state_dict": projector.state_dict(),
        "policy_lora_state_dict": lora_weights,
        "lora_rank": 8,
    }, str(ckpt_path))

    class MockTokenizer:
        vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "user": 4, "assistant": 5}
        def encode(self, s, **kw): return [1, 4, 10, 2, 1, 5]
        def decode(self, ids, **kw): return "4"

    eval_args = [
        "evaluate.py",
        "--test-file", str(dummy_test_file),
        "--checkpoint", str(ckpt_path),
        "--tokenizer-dir", "models/v3/tokenizer",
        "--output-json", str(dummy_output_json),
    ]

    with patch("cli.vision.evaluate.Tokenizer.load", return_value=MockTokenizer()):
        with patch.object(sys, "argv", eval_args):
            main()

    assert os.path.exists(str(dummy_output_json))
    with open(dummy_output_json) as f:
        data = json.load(f)
    assert "test_split" in data
    assert data["test_split"]["accuracy"] == 100.0
