"""
Comprehensive Unit Tests for Production Foundation Model Evaluation Platform.
"""

import math
import os
import shutil
import tempfile
import numpy as np
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.evaluation.contract import (
    compute_file_sha256,
    ErrorReconciliation,
    MissingTestSetError,
    RunDirectoryManager,
)
from llm.evaluation.mcq_engine import (
    MCQEngine,
    MultipleChoiceExample,
    MultipleChoicePrediction,
)
from llm.evaluation.lm_harness import LanguageModelingHarness
from llm.evaluation.code_evaluator import CodeEvaluator
from llm.evaluation.reasoning_evaluator import ReasoningEvaluator
from llm.evaluation.calibration import CalibrationEvaluator
from llm.evaluation.contamination_auditor import ContaminationAuditor


@pytest.fixture
def tiny_model() -> GPTModel:
    """Instantiate a tiny 2-layer GPT model for deterministic unit testing."""
    cfg = ModelConfig(
        vocab_size=100,
        context_length=64,
        embedding_dim=64,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=128,
        device="cpu",
        dtype="float32",
        seed=42,
    )
    return GPTModel(cfg, seed=42)


@pytest.fixture
def mock_tokenizer() -> Tokenizer:
    """Mock tokenizer mapping chars/words to integer IDs."""
    tok = Tokenizer()
    # Populate a simple vocabulary
    tok.vocab.token_to_id = {f"token_{i}": i for i in range(100)}
    tok.vocab.id_to_token = {i: f"token_{i}" for i in range(100)}
    tok.vocab.token_to_id["<|endofdoc|>"] = 99
    tok.vocab.id_to_token[99] = "<|endofdoc|>"
    # Simple deterministic encode
    tok.encode = lambda text, allowed_special=True: [abs(hash(w)) % 90 + 1 for w in text.split()] or [1]
    tok.decode = lambda ids, skip_special_tokens=True: " ".join([f"w_{i}" for i in ids])
    return tok


# ─── 1. MCQ Engine Tests ───────────────────────────────────────────────────

def test_mcq_engine_scoring_and_selection(tiny_model: GPTModel, mock_tokenizer: Tokenizer):
    """Test candidate scoring and length-normalized selection."""
    engine = MCQEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        device=torch.device("cpu"),
        dtype=torch.float32,
        scoring_policy="length_normalized",
    )

    example = MultipleChoiceExample(
        id="q1",
        prompt="What is the capital of France?",
        choices=[" Paris", " London", " Berlin", " Madrid"],
        gold_index=0,
        category="geography",
    )

    pred = engine.score_single_example(example)
    assert isinstance(pred, MultipleChoicePrediction)
    assert pred.example_id == "q1"
    assert len(pred.choice_scores) == 4
    assert 0 <= pred.predicted_index < 4
    assert 0.0 <= pred.confidence <= 1.0


def test_mcq_engine_benchmark_aggregation(tiny_model: GPTModel, mock_tokenizer: Tokenizer):
    """Test full benchmark aggregation and error reconciliation."""
    engine = MCQEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    examples = [
        MultipleChoiceExample(id=f"ex_{i}", prompt=f"Question {i}", choices=[" A", " B"], gold_index=i % 2)
        for i in range(10)
    ]

    res = engine.evaluate_benchmark("test_bench", "1.0", examples)
    assert res.total_examples == 10
    assert res.completed_examples == 10
    assert res.errors.reconcile() is True
    assert 0.0 <= res.accuracy <= 1.0


# ─── 2. Language Modeling & Test Set Protection ────────────────────────────

def test_lm_harness_test_split_protection(tiny_model: GPTModel):
    """Test that missing test split fails loudly with MissingTestSetError (no silent fallback)."""
    harness = LanguageModelingHarness(
        model=tiny_model,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    with pytest.raises(MissingTestSetError):
        harness.evaluate_binary_split("non_existent_test_split.bin", split_name="test")


# ─── 3. Sandboxed Code Execution ───────────────────────────────────────────

def test_code_sandbox_execution_success(tiny_model: GPTModel, mock_tokenizer: Tokenizer):
    """Test sandboxed execution of correct Python code."""
    evaluator = CodeEvaluator(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        device=torch.device("cpu"),
        timeout_seconds=2.0,
        max_memory_mb=128,
    )

    code = "def add(a, b):\n    return a + b"
    test_code = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"

    res = evaluator.execute_in_sandbox(code, test_code)
    assert res["passed"] is True
    assert res["status"] == "PASSED"


def test_code_sandbox_timeout_handling(tiny_model: GPTModel, mock_tokenizer: Tokenizer):
    """Test that infinite loops are securely terminated by timeout quota."""
    evaluator = CodeEvaluator(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        device=torch.device("cpu"),
        timeout_seconds=0.5,
        max_memory_mb=128,
    )

    infinite_code = "def loop():\n    while True: pass\nloop()"
    res = evaluator.execute_in_sandbox(infinite_code, "")
    assert res["passed"] is False
    assert res["status"] == "TIMEOUT"


# ─── 4. Mathematical Reasoning ─────────────────────────────────────────────

def test_reasoning_answer_extraction():
    """Test deterministic numeric extraction across diverse formats."""
    assert ReasoningEvaluator.extract_numeric_answer("The final answer is #### 42") == "42"
    assert ReasoningEvaluator.extract_numeric_answer("So \\boxed{3.14} is the answer.") == "3.14"
    assert ReasoningEvaluator.extract_numeric_answer("Therefore, x = -15") == "-15"
    assert ReasoningEvaluator.extract_numeric_answer("Calculation gives 1,250 dollars.") == "1250"


# ─── 5. Calibration & ECE ──────────────────────────────────────────────────

def test_calibration_ece_calculation():
    """Test Expected Calibration Error calculation on known arrays."""
    confs = [0.9, 0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6, 0.5]
    accs = [True, True, True, True, True, False, False, False, False, False]

    calib = CalibrationEvaluator.compute_ece(confs, accs, num_bins=5)
    assert "expected_calibration_error" in calib
    assert "max_calibration_error" in calib
    assert calib["total_samples"] == 10
    assert 0.0 <= calib["expected_calibration_error"] <= 1.0


# ─── 6. Contamination Auditing ─────────────────────────────────────────────

def test_contamination_ngram_extraction():
    """Test 13-gram extraction and normalized overlap detection."""
    auditor = ContaminationAuditor(ngram_size=5)
    text = "The quick brown fox jumps over the lazy dog in the forest"
    ngrams = auditor.extract_ngrams(text)
    assert len(ngrams) > 0
    assert "the quick brown fox jumps" in ngrams
