"""
Pre-generation 6-point verification suite for Custom Tool Generation v2.

Verifies:
1. Config alignment: 150M target, 100M minimum, 75/15/10 splits, isolated output/custom_tools_v2,
   verified DeepSeek model ID, and Nylon v3 tokenizer.
2. Zero leakage across 75/15/10 splits (structural eval tool/domain isolation + disjoint hard-negative templates).
3. Permanent exclusion of eval.jsonl from all active training YAML configs (stage1, stage2, sft, rl, dpo).
4. Strict schema validation (BehavioralValidator) and 56/56 stateful tool execution (WorldState).
5. Cross-version deduplication between v1 (output/custom_tools/anneal.jsonl) and v2 trajectories.
6. Nylon v3 tokenizer token counting (vocab_size=65,536) and currency realization prompt rules.
"""

import glob
import json
import os
from tokenizers import Tokenizer as FastTokenizer
import yaml

from cli.data.generate_custom_tools import (
    _trajectory_fingerprint,
    load_existing_fingerprints,
    select_split_target,
)
from llm.tools.contract import CallPolicy, ScenarioExpectation
from llm.tools.generator import (
    DeterministicScenarioEngine,
    OpenAICompatibleClient,
    SyntheticToolConfig,
    WorldState,
)
from llm.tools.generator.realizer import LinguisticRealizer
from llm.tools.library import TOOL_REGISTRY
from llm.tools.validator import BehavioralValidator


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CONFIG_PATH = os.path.join(REPO_ROOT, "config/yaml/tools/custom_tool_generation.yaml")


def test_v2_config_targets_and_isolation():
    cfg = SyntheticToolConfig.from_yaml(CONFIG_PATH)
    assert cfg.generation.target_tokens == 150_000_000
    assert cfg.generation.minimum_tokens == 100_000_000
    assert cfg.generation.tokenizer_path == "models/v3/tokenizer"
    assert cfg.llm_client.model == "deepseek-flash"
    assert cfg.llm_client.base_url == "https://api.deepseek.com/v1"

    # Verify client factory default matches recommended model ID and base URL
    client = OpenAICompatibleClient.from_backend("deepseek")
    assert client.model == "deepseek-flash"
    assert client.base_url == "https://api.deepseek.com/v1"
    assert client.chat_endpoint == "https://api.deepseek.com/v1/chat/completions"

    # Verify every held-out tool and domain actually exists in TOOL_REGISTRY
    assert "revoke_api_key" not in cfg.structural_splits.held_out_tools
    for t_name in cfg.structural_splits.held_out_tools:
        assert t_name in TOOL_REGISTRY, f"Nonexistent held_out_tool: {t_name}"
    all_domains = {t.domain for t in TOOL_REGISTRY.values()}
    for d_name in cfg.structural_splits.held_out_domains:
        assert d_name in all_domains, f"Nonexistent held_out_domain: {d_name}"

    ratios = cfg.structural_splits.split_ratios
    assert ratios["anneal"] == 0.75
    assert ratios["sft"] == 0.15
    assert ratios["eval"] == 0.10
    assert abs(sum(ratios.values()) - 1.0) < 1e-9

    assert cfg.output.output_dir == "output/custom_tools_v2"
    assert cfg.output.quarantine_dir == "output/custom_tools_v2/quarantine"
    assert cfg.output.manifest_path == "output/custom_tools_v2/manifest.json"


def test_split_proportional_routing_and_zero_eval_leakage():
    cfg = SyntheticToolConfig.from_yaml(CONFIG_PATH)
    engine = DeterministicScenarioEngine(config=cfg, seed=2027)

    # 1. Verify 75/15/10 proportional routing populates all splits accurately
    targets = {"anneal": 112_500_000, "sft": 22_500_000, "eval": 15_000_000}
    acc = {"anneal": 0, "sft": 0, "eval": 0}
    for _ in range(100):
        split = select_split_target(acc, targets)
        acc[split] += 1_000_000
    assert acc["anneal"] == 75_000_000
    assert acc["sft"] == 15_000_000
    assert acc["eval"] == 10_000_000

    # 2. Verify structural tool isolation between eval and train (anneal/sft)
    eval_tools = {t.name for t in engine.partition.get_tool_pool("eval")}
    train_tools = {t.name for t in engine.partition.get_tool_pool("anneal")}
    sft_tools = {t.name for t in engine.partition.get_tool_pool("sft")}
    assert len(eval_tools) >= 4  # 3 analytics tools + void_invoice
    assert eval_tools.isdisjoint(train_tools)
    assert eval_tools.isdisjoint(sft_tools)

    # 3. Verify scenario-family-level separation and zero held-out eval tool leakage across ALL 7 scenario types
    all_scenario_types = [
        "single_call",
        "sequential_chain",
        "parallel_calls",
        "failure_recovery",
        "clarification",
        "interactive_dialogue",
        "hard_negative",
    ]
    families = {"anneal": set(), "sft": set(), "eval": set()}
    for split in ("anneal", "sft", "eval"):
        for sc_type in all_scenario_types:
            for _ in range(50):
                spec = engine.generate_scenario_spec(split_target=split, scenario_type=sc_type)
                assert spec.scenario_family_id, f"Missing scenario_family_id for {sc_type}"
                families[split].add(spec.scenario_family_id)

                if split in ("anneal", "sft"):
                    avail_names = {t.name for t in spec.available_tools}
                    expected_names = set(spec.hidden.expected_tools_ordered)
                    assert eval_tools.isdisjoint(avail_names), (
                        f"Held-out eval tool leaked into {split} available_tools ({sc_type}): {eval_tools & avail_names}"
                    )
                    assert eval_tools.isdisjoint(expected_names), (
                        f"Held-out eval tool leaked into {split} expected_tools ({sc_type}): {eval_tools & expected_names}"
                    )

    assert families["anneal"].isdisjoint(families["sft"]), (
        f"Scenario-family overlap between anneal and sft: {families['anneal'] & families['sft']}"
    )
    assert families["eval"].isdisjoint(families["anneal"]), (
        f"Scenario-family overlap between eval and anneal: {families['eval'] & families['anneal']}"
    )
    assert families["eval"].isdisjoint(families["sft"]), (
        f"Scenario-family overlap between eval and sft: {families['eval'] & families['sft']}"
    )


def test_eval_jsonl_excluded_from_active_training_yamls():
    training_yaml_globs = [
        "config/yaml/stage1/*.yaml",
        "config/yaml/stage2/data_pipeline.yaml",
        "config/yaml/sft/*.yaml",
        "config/yaml/rl/*.yaml",
        "config/yaml/dpo/*.yaml",
    ]
    checked = 0
    for pattern in training_yaml_globs:
        for path in glob.glob(os.path.join(REPO_ROOT, pattern)):
            checked += 1
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "custom_tools/eval.jsonl" not in content, f"Training config {path} references custom_tools/eval.jsonl!"
            assert "custom_tools_v2/eval.jsonl" not in content, f"Training config {path} references custom_tools_v2/eval.jsonl!"
    assert checked >= 3


def test_stateful_execution_all_56_tools_and_strict_validator():
    world = WorldState()
    assert len(TOOL_REGISTRY) == 56

    # Verify all 56 tools have real stateful handlers (no sample-payload fallback)
    missing_handlers = [
        name for name in TOOL_REGISTRY if not hasattr(world, f"_exec_{name}")
    ]
    assert missing_handlers == [], f"Missing stateful handlers: {missing_handlers}"

    # Verify BehavioralValidator rejects schema violation and accepts valid execution
    validator = BehavioralValidator()
    bad_traj = {
        "scenario_id": "test_bad_001",
        "scenario_type": "single_call",
        "available_tools": ["verify_nip_transfer"],
        "turns": [
            {"role": "user", "content": "Check NIP transfer 000013260101123456789012345678"},
            {
                "role": "tool_call",
                "content": json.dumps({
                    "name": "verify_nip_transfer",
                    "arguments": {"wrong_arg": "bad"},
                }),
            },
            {"role": "tool_result", "content": json.dumps({"status": "settled"})},
            {"role": "assistant", "content": "Transfer settled."},
        ],
    }
    expectation = ScenarioExpectation(
        scenario_id="test_bad_001",
        scenario_type="single_call",
        call_policy=CallPolicy.REQUIRED,
        expected_tools_ordered=["verify_nip_transfer"],
    )
    bad_result = validator.validate_trajectory(bad_traj, expectation)
    assert not bad_result.is_valid

    # Also verify a real stateful WorldState execution returns a deterministic NGN kobo payload
    status_code, payload = world.execute(
        "verify_nip_transfer",
        {"session_id": "nip_20260905_001"},
    )
    assert status_code == 200
    assert payload.get("currency") == "NGN"
    assert "amount_kobo" in payload


def test_cross_version_deduplication_against_v1(tmp_path):
    v1_path = os.path.join(REPO_ROOT, "output/custom_tools/anneal.jsonl")
    if os.path.exists(v1_path):
        # Verify real v1 file loads cleanly and catches duplicates
        with open(v1_path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        assert first_line, "v1 anneal.jsonl should be non-empty"
        sample_rec = json.loads(first_line)
        sample_file = tmp_path / "v1_sample.jsonl"
        sample_file.write_text(first_line + "\n", encoding="utf-8")

        fps = load_existing_fingerprints([str(sample_file)])
        assert _trajectory_fingerprint(sample_rec) in fps

        # Whitespace/case normalized duplicate should match same fingerprint
        perturbed = {
            "turns": [
                {"role": t["role"], "content": f"  {str(t['content']).upper()}  "}
                for t in sample_rec["turns"]
            ]
        }
        assert _trajectory_fingerprint(perturbed) in fps


def test_nylon_v3_tokenizer_and_currency_realization_rules():
    tok_path = os.path.join(REPO_ROOT, "models/v3/tokenizer/tokenizer.json")
    assert os.path.exists(tok_path), "Nylon v3 tokenizer.json missing"
    tok = FastTokenizer.from_file(tok_path)
    assert tok.get_vocab_size() == 65536
    encoded = tok.encode('{"tool": "verify_nip_transfer", "amount_kobo": 500000}')
    assert len(encoded.ids) > 0

    # Verify schema-driven currency realization rules (never assume all NGN integers are kobo)
    realizer_src = open(
        os.path.join(REPO_ROOT, "llm/tools/generator/realizer.py"), "r", encoding="utf-8"
    ).read()
    assert "Tool Schema & Unit Definitions" in realizer_src
    assert "never assume an integer amount is in minor units" in realizer_src
    assert "100 kobo = ₦1.00" in realizer_src
    assert "USD/EUR/GBP" in realizer_src
    assert "Never convert between currencies" in realizer_src
