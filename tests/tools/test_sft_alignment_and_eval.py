"""
Verification tests for SFT Data Alignment (ToolCallingAdapter + sft_data.yaml)
and Commercial SFT Evaluation Suites (tool/constraint/conversation/reasoning + held-out eval.jsonl).
"""

import json
import yaml

from llm.sft.data.adapters.tools import ToolCallingAdapter
from llm.sft.eval.constraint_evaluator import DEFAULT_CONSTRAINT_TESTS
from llm.sft.eval.conversation_evaluator import DEFAULT_CONVERSATION_PROBES
from llm.sft.eval.models import PILLAR_WEIGHTS, SFTEvalConfig
from llm.sft.eval.reasoning_evaluator import DEFAULT_MATH_TASKS
from llm.sft.eval.tool_evaluator import (
    DEFAULT_TOOL_TEST_CASES,
    ToolEvaluator,
    load_held_out_eval_cases,
)


def test_sft_tool_adapter_injects_system_prompt_with_tool_schemas():
    adapter = ToolCallingAdapter()
    raw = {
        "scenario_id": "sing_sft_100001",
        "scenario_type": "single_call",
        "available_tools": ["verify_nip_transfer", "get_naira_wallet_balance"],
        "turns": [
            {"role": "user", "content": "Verify NIP session nip_20260905_001."},
            {
                "role": "assistant",
                "content": '<|tool_call|>\n{"name": "verify_nip_transfer", "arguments": {"session_id": "nip_20260905_001"}}\n<|/tool_call|>',
            },
            {
                "role": "tool",
                "content": '<|tool_response|>\n{"status": "settled", "amount_kobo": 45000000, "currency": "NGN"}\n<|/tool_response|>',
            },
            {"role": "assistant", "content": "NIP transfer settled for ₦450,000.00."},
        ],
    }
    sample = adapter.adapt_record(raw, source_name="custom_verified_tools_v2")
    assert sample is not None
    assert sample.messages[0].role == "system"
    assert "verify_nip_transfer" in sample.messages[0].content
    assert "expected_amount_kobo" in sample.messages[0].content
    assert "<|tool_call|>" in sample.messages[0].content


def test_sft_data_and_eval_configs_aligned_and_weights_sum_to_one():
    with open("config/yaml/sft/sft_data.yaml", "r", encoding="utf-8") as f:
        sft_cfg = yaml.safe_load(f)

    pillar_sum = sum(p["weight"] for p in sft_cfg["pillars"].values())
    assert abs(pillar_sum - 1.0) < 1e-9
    assert sft_cfg["validation_split"] == 0.05
    assert sft_cfg["test_split"] == 0.05
    assert sft_cfg["pillars"]["tools"]["weight"] == 0.35
    tool_src = sft_cfg["pillars"]["tools"]["sources"][0]
    assert tool_src["file_path"] == "output/custom_tools"

    assert abs(sum(PILLAR_WEIGHTS.values()) - 1.0) < 1e-9
    eval_cfg = SFTEvalConfig.load("config/yaml/sft/sft_eval.yaml")
    assert eval_cfg.held_out_tool_eval_path == "output/sft/final/test.jsonl"
    assert eval_cfg.held_out_tool_eval_limit == 25


def test_sft_eval_commercial_coverage_and_held_out_loader(tmp_path):
    assert len(DEFAULT_TOOL_TEST_CASES) >= 14
    assert len(DEFAULT_CONSTRAINT_TESTS) >= 8
    assert len(DEFAULT_CONVERSATION_PROBES) >= 8
    assert len(DEFAULT_MATH_TASKS) >= 8

    # Verify SFT test.jsonl ChatML format (messages with system tool JSON) loads cleanly into ToolTestCase
    sft_test_file = tmp_path / "test.jsonl"
    adapter = ToolCallingAdapter()
    raw_rec = {
        "scenario_id": "sing_test_999001",
        "scenario_type": "single_call",
        "available_tools": ["void_invoice", "query_metrics"],
        "turns": [
            {"role": "user", "content": "Void invoice inv_7001 because of duplicate billing."},
            {
                "role": "assistant",
                "content": '<|tool_call|>\n{"name": "void_invoice", "arguments": {"invoice_id": "inv_7001", "reason": "duplicate billing"}}\n<|/tool_call|>',
            },
            {
                "role": "tool",
                "content": '<|tool_response|>\n{"invoice_id": "inv_7001", "status": "voided"}\n<|/tool_response|>',
            },
            {"role": "assistant", "content": "Invoice inv_7001 has been voided."},
        ],
    }
    sft_sample = adapter.adapt_record(raw_rec, source_name="custom_verified_tools_v2")
    assert sft_sample is not None
    sft_test_file.write_text(json.dumps(sft_sample.to_training_dict()) + "\n", encoding="utf-8")
    loaded = load_held_out_eval_cases(str(sft_test_file), max_cases=10)
    assert len(loaded) == 1
    assert loaded[0].expected_tool_name == "void_invoice"
    assert "invoice_id" in loaded[0].required_args
    assert loaded[0].simulated_tool_response == {"invoice_id": "inv_7001", "status": "voided"}

    # Verify ToolEvaluator catches NGN->USD currency hallucination on Turn 2
    evaluator = ToolEvaluator()
    nip_case = next(c for c in DEFAULT_TOOL_TEST_CASES if c.test_id == "ng_nip_transfer_verify")

    def bad_usd_model(messages):
        if any(m["role"] == "tool" for m in messages):
            return "The GTBank transfer of $450,000 has settled."
        return '<|tool_call|>\n{"name": "verify_nip_transfer", "arguments": {"session_id": "nip_20260905_001"}}\n<|/tool_call|>'

    bad_res = evaluator.evaluate_test_case(nip_case, bad_usd_model)
    assert not bad_res["passed"]
    assert any("forbidden_hallucination" in e for e in bad_res["errors"])

    def good_ngn_model(messages):
        if any(m["role"] == "tool" for m in messages):
            return "The GTBank NIP transfer of ₦450,000.00 has settled."
        return '<|tool_call|>\n{"name": "verify_nip_transfer", "arguments": {"session_id": "nip_20260905_001"}}\n<|/tool_call|>'

    good_res = evaluator.evaluate_test_case(nip_case, good_ngn_model)
    assert good_res["passed"]
