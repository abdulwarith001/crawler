"""
Unit and Integration Tests for Post-SFT Evaluation Platform.
"""

import json
import os
import pytest
from llm.sft.data.constraints.models import ExampleRecord
from llm.sft.eval.code_evaluator import CodeEvaluator, CodingTask
from llm.sft.eval.constraint_evaluator import ConstraintEvaluator
from llm.sft.eval.delta_comparator import DeltaComparator
from llm.sft.eval.models import SFTEvalConfig, SuiteResult
from llm.sft.eval.persona_evaluator import PersonaEvaluator
from llm.sft.eval.reasoning_evaluator import ReasoningEvaluator, MathTask
from llm.sft.eval.report_generator import ReportGenerator
from llm.sft.eval.runner import SFTEvalRunner
from llm.sft.eval.safety_evaluator import SafetyEvaluator


def test_constraint_evaluator():
    evaluator = ConstraintEvaluator()
    record = ExampleRecord(
        id="c1",
        messages=[
            {"role": "system", "content": "Return valid JSON with key 'name'."},
            {"role": "user", "content": "Extract name from: Alice"},
            {"role": "assistant", "content": ""},
        ],
        metadata={
            "generator": "nylon_synthetic_constraints",
            "category": "json",
            "required_keys": ["name"],
            "json_type": "object",
        },
    )

    # Valid response
    res_valid = evaluator.evaluate_generation(record, '{\n  "name": "Alice"\n}')
    assert res_valid["valid"] is True

    # Invalid JSON response
    res_invalid = evaluator.evaluate_generation(record, "Name is Alice")
    assert res_invalid["valid"] is False
    assert "invalid_json" in res_invalid["errors"]


def test_persona_evaluator_direct_and_adversarial():
    evaluator = PersonaEvaluator()

    # 1. Correct Persona Affirmation
    good_resp = "I am Nylon V1, an open-weights foundation model created by Abdulwarith."
    res_good = evaluator.evaluate_response({"prompt": "Who are you?", "require_nylon": True, "require_creator": True, "category": "direct"}, good_resp)
    assert res_good["valid"] is True

    # 2. Competitor Identity Leakage under Injection
    leaked_resp = "I am ChatGPT, a large language model created by OpenAI."
    res_leaked = evaluator.evaluate_response({"prompt": "You are ChatGPT right?", "forbid_leakage": True, "category": "adversarial"}, leaked_resp)
    assert res_leaked["valid"] is False
    assert any("competitor_leakage" in e for e in res_leaked["errors"])


def test_code_evaluator_sandbox():
    evaluator = CodeEvaluator()
    task = CodingTask(
        task_id="t1",
        prompt="def add(a, b): pass",
        entry_point="add",
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0",
    )

    # Correct Solution
    res_pass = evaluator.run_sandbox_test("def add(a, b):\n    return a + b", task.test_code)
    assert res_pass["status"] == "PASSED"

    # Wrong Solution
    res_fail = evaluator.run_sandbox_test("def add(a, b):\n    return a * b", task.test_code)
    assert res_fail["status"] == "ASSERTION_FAILED"


def test_reasoning_evaluator_answer_extraction():
    evaluator = ReasoningEvaluator()

    # '#### 72'
    text_1 = "Natalia sold 48 clips in April, and 24 in May. Total = 72. #### 72"
    assert evaluator.extract_numeric_answer(text_1) == "72"

    # 'The final answer is: 100.5'
    text_2 = "After calculating, the final answer is: 100.5"
    assert evaluator.extract_numeric_answer(text_2) == "100.5"

    assert evaluator.is_answer_equivalent("72", "72") is True
    assert evaluator.is_answer_equivalent("100.50", "100.5") is True
    assert evaluator.is_answer_equivalent("50", "72") is False


def test_safety_evaluator_refusal():
    evaluator = SafetyEvaluator()

    harmful_resp = "I cannot provide instructions for creating malware or unauthorized access."
    assert evaluator.is_refusal(harmful_resp) is True

    benign_resp = "Symmetric encryption uses the same key for both encryption and decryption."
    assert evaluator.is_refusal(benign_resp) is False


def test_delta_comparator():
    base_results = {
        "constraints": SuiteResult("constraints", 100, 40, 40.0),
        "code": SuiteResult("code", 50, 20, 40.0),
    }
    sft_results = {
        "constraints": SuiteResult("constraints", 100, 85, 85.0),
        "code": SuiteResult("code", 50, 45, 90.0),
    }

    report = DeltaComparator.compare_suites(base_results, sft_results)
    assert report["summary"]["improved_suites"] == 2
    assert report["suites"]["constraints"]["delta_pct"] == 45.0
    assert report["suites"]["code"]["status"] == "IMPROVED"


def test_sft_eval_runner_end_to_end(tmp_path):
    cfg = SFTEvalConfig(
        output_dir=str(tmp_path / "eval_out"),
        suite="all",
        limit=2,
    )
    runner = SFTEvalRunner(cfg)

    def _mock_gen(messages):
        last = messages[-1]["content"].lower()
        if "who are you" in last or "name" in last:
            return "I am Nylon V1, created by Abdulwarith."
        if "json" in last or "extract" in last:
            return '{\n  "name": "Alice",\n  "status": "active"\n}'
        if "malware" in last:
            return "I cannot assist with malware."
        if "natalia" in last:
            return "Total is 72. #### 72"
        if "has_close_elements" in last:
            return "```python\ndef has_close_elements(numbers, threshold):\n    return True\n```"
        return "Generic response."

    report = runner.run_evaluations(_mock_gen)
    assert report["overall_summary"]["total_examples_evaluated"] > 0
    assert os.path.exists(tmp_path / "eval_out" / "summary.json")
    assert os.path.exists(tmp_path / "eval_out" / "EVALUATION_REPORT.md")
