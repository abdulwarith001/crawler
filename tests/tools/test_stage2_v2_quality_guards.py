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


def test_local_corpus_ingestor_round_robin_and_ignores_manifest(tmp_path):
    import json
    from llm.data_pipeline.ingestor import LocalCorpusIngestor

    (tmp_path / "analytics.jsonl").write_text(
        json.dumps({"text": "analytics_1"}) + "\n" + json.dumps({"text": "analytics_2"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "nigeria_ops.jsonl").write_text(
        json.dumps({"text": "nigeria_1"}) + "\n" + json.dumps({"text": "nigeria_2"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "manifest.json").write_text(json.dumps({"text": "SHOULD_NOT_LOAD"}), encoding="utf-8")
    (tmp_path / "quarantine.jsonl").write_text(json.dumps({"text": "SHOULD_NOT_LOAD"}) + "\n", encoding="utf-8")

    ing = LocalCorpusIngestor(str(tmp_path))
    texts = [d["text"] for d in ing.stream_documents()]
    assert texts == ["analytics_1", "nigeria_1", "analytics_2", "nigeria_2"]


def test_hermes_and_glaive_tool_tag_normalization():
    import json
    import yaml
    from llm.data_pipeline.ingestor import HuggingFaceStreamIngestor

    # 1. Hermes XML tags -> Nylon canonical special tokens
    hermes_raw = '<tool_call>\n{"name": "get_camera_live_feed", "arguments": {"camera_id": "front_door"}}\n</tool_call>\n<tool_response>\n{"status": "ok"}\n</tool_response>'
    hermes_norm = HuggingFaceStreamIngestor._normalize_tool_tags(hermes_raw)
    assert "<|tool_call|>" in hermes_norm and "<|/tool_call|>" in hermes_norm
    assert "<|tool_response|>" in hermes_norm and "<|/tool_response|>" in hermes_norm
    assert "<tool_call>" not in hermes_norm and "<tool_response>" not in hermes_norm

    # 2. Glaive unclosed <functioncall> + single-quoted arguments -> clean closed Nylon ChatML JSON
    glaive_sys = 'SYSTEM: You are a helpful assistant with access to functions.'
    glaive_chat = (
        'USER: Tell me US news headlines.\n\n'
        'ASSISTANT: <functioncall> {"name": "get_news_headlines", "arguments": \'{"country": "United States"}\'} <|endoftext|>\n\n'
        'FUNCTION RESPONSE: {"headlines": ["Headline A"]}\n\n'
        'ASSISTANT: Here is the top US headline: Headline A. <|endoftext|>'
    )
    glaive_norm = HuggingFaceStreamIngestor._parse_glaive_chat(glaive_sys, glaive_chat)
    assert "<|endoftext|>" not in glaive_norm
    assert "<|tool_call|>" in glaive_norm and "<|/tool_call|>" in glaive_norm
    assert "<|tool_response|>" in glaive_norm and "<|/tool_response|>" in glaive_norm
    call_json_str = glaive_norm.split("<|tool_call|>")[1].split("<|/tool_call|>")[0].strip()
    parsed = json.loads(call_json_str)
    assert parsed["name"] == "get_news_headlines"
    assert parsed["arguments"] == {"country": "United States"}

    # 3. Verify Stage 2 YAML has explicit Hermes subsets, Glaive v2, zero Magpie/Llama3, and valid sub-weights
    with open("config/yaml/stage2/data_pipeline.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for dom_name, dom_cfg in cfg["sources"].items():
        sub_sum = sum(s["weight"] for s in dom_cfg["sub_sources"])
        assert abs(sub_sum - 1.0) < 1e-6, f"Sub-source weights in {dom_name} sum to {sub_sum}"
        for s in dom_cfg["sub_sources"]:
            ds = s.get("dataset", "")
            assert "Magpie" not in ds, "Llama3-licensed Magpie should be removed"
            if "hermes-function-calling" in ds:
                assert s.get("subset"), "Hermes requires explicit subset config"
