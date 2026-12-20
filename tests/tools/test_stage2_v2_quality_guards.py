"""Unit tests for Stage 2 v2 quality guards (SQL/CSV dump filter, EOT scrubber, and YAML config)."""

import math
import yaml

from llm.data_pipeline.filters import CodeQualityFilter, CompositeQualityFilter
from llm.data_pipeline.normalizer import DocumentNormalizer


def test_code_filter_rejects_sql_insert_dumps_and_numeric_tables():
    cf = CodeQualityFilter()

    sql_dump = "\n".join(
        f"INSERT INTO ref.mst_wilayah VALUES ('0518{i}', 'Row {i}', 4, 'ID', NULL);"
        for i in range(10)
    )
    ok, reason = cf.filter(sql_dump, language="sql")
    assert ok is False and "SQL INSERT" in (reason or "")

    csv_log = "\n".join(
        f"{420 + i},2007-01-18T03:51:55.{i},58.0578,69.6779,3383.471,3687.487,-13.3379"
        for i in range(10)
    )
    ok, reason = cf.filter(csv_log, language="typescript")
    assert ok is False and "CSV/TSV" in (reason or "")

    clean_py = (
        "def calculate_fee(amount_kobo: int, rate_bps: int) -> int:\n"
        "    if amount_kobo < 0:\n"
        "        raise ValueError('negative amount')\n"
        "    fee = (amount_kobo * rate_bps) // 10000\n"
        "    return fee\n"
    )
    ok, reason = cf.filter(clean_py, language="python")
    assert ok is True and reason is None

    # CompositeQualityFilter routes 'code_anchor' through CodeQualityFilter
    comp = CompositeQualityFilter()
    ok, _ = comp.filter_document(sql_dump, domain="code_anchor", metadata={"language": "sql"})
    assert ok is False


def test_normalizer_strips_leaked_third_party_eot_but_preserves_nylon_tokens():
    norm = DocumentNormalizer()
    raw = "<|im_start|>assistant\nHere is your result.<|endoftext|>\n<|tool_call|>{\"name\": \"check_kyc_status\"}<|/tool_call|><|im_end|>"
    cleaned = norm.normalize(raw)
    assert "<|endoftext|>" not in cleaned
    assert "<|im_start|>" in cleaned
    assert "<|im_end|>" in cleaned
    assert "<|tool_call|>" in cleaned


def test_stage2_v2_yaml_weights_sum_to_one():
    with open("config/yaml/stage2/data_pipeline.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["corpus"]["target_tokens"] == 8_000_000_000
    sources = cfg["sources"]
    total_w = sum(v["mixture_weight"] for v in sources.values())
    assert math.isclose(total_w, 1.0, abs_tol=1e-6)
    # Every source writes to its own distinct domain folder (zero flooding)
    domains = [v["domain"] for v in sources.values()]
    assert len(domains) == len(set(domains)) == 5
