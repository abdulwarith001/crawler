try:
    import pytest
except ImportError:
    pytest = None
import sys
from llm.tools.contract import ToolContract, RecoveryEdge
from llm.tools.library import TOOL_REGISTRY
from llm.tools.generator.world import WorldState, DETERMINISTIC_ARTICLE_FIXTURES
from llm.tools.generator.scenario_engine import DeterministicScenarioEngine
from llm.tools.validator import BehavioralValidator


def test_article_fixtures_deterministic():
    world = WorldState(seed=42)
    billing_url = "https://docs.enterprise.internal/policies/billing-v1"
    code, payload = world.execute("scrape_article_text", {"url": billing_url})
    assert code == 200
    assert payload["status"] == "success"
    assert "Billing" in payload["title"]
    assert "Net-30" in payload["body"]


def test_recovery_edge_on_contracts():
    storage_tool = TOOL_REGISTRY["download_file"]
    assert storage_tool.recovery_edge is not None
    assert storage_tool.recovery_edge.fallback_tool == "list_files"

    crm_tool = TOOL_REGISTRY["update_customer"]
    assert crm_tool.recovery_edge is not None
    assert crm_tool.recovery_edge.fallback_tool == "search_customers"


def test_recovery_edge_declared_in_scenario_available_tools():
    from llm.tools.generator.config import SyntheticToolConfig
    cfg = SyntheticToolConfig()
    pool = list(TOOL_REGISTRY.values())
    engine = DeterministicScenarioEngine(config=cfg, seed=42)
    spec = engine._build_failure_recovery("fail_test_1", "anneal", pool, "support_agent")
    tool = next(t for t in spec.available_tools if t.name == spec.hidden_ground_truth.expected_tools_ordered[0])
    if tool.recovery_edge:
        avail_names = [t.name for t in spec.available_tools]
        assert tool.recovery_edge.fallback_tool in avail_names


def test_fact_based_contradiction_validation():
    validator = BehavioralValidator()
    
    # Trajectory where tool returned shipment status in_transit, but assistant says "no shipment status was returned"
    contradictory_traj = {
        "id": "test_contra_1",
        "available_tools": ["track_shipment"],
        "turns": [
            {"role": "user", "content": "Track shipment target_123"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "track_shipment", "arguments": {"tracking_number": "target_123"}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "tracking_number": "target_123", "shipment_status": "in_transit"}\n<|/tool_response|>'},
            {"role": "assistant", "content": "No shipment status information was returned for tracking number target_123."},
        ]
    }
    res_bad = validator.validate_trajectory(contradictory_traj)
    assert not res_bad.is_valid
    assert any("CONTRADICTION_VIOLATION" in err for err in res_bad.errors)

    # Valid trajectory where assistant reports the in-transit status
    valid_traj = {
        "id": "test_valid_1",
        "available_tools": ["track_shipment"],
        "turns": [
            {"role": "user", "content": "Track shipment target_123"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "track_shipment", "arguments": {"tracking_number": "target_123"}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "tracking_number": "target_123", "shipment_status": "in_transit"}\n<|/tool_response|>'},
            {"role": "assistant", "content": "The package target_123 is currently in transit."},
        ]
    }
    res_good = validator.validate_trajectory(valid_traj)
    assert res_good.is_valid


def test_epistemic_truth_temporal_constraint_violation():
    validator = BehavioralValidator()

    # Assistant claims logs are for "the last two hours", but tool was called without time filters
    traj = {
        "id": "test_epistemic_time",
        "available_tools": ["fetch_service_logs"],
        "turns": [
            {"role": "user", "content": "Get logs for auth-service"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "fetch_service_logs", "arguments": {"service_name": "auth-service"}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "service": "auth-service", "logs": ["log1", "log2"]}\n<|/tool_response|>'},
            {"role": "assistant", "content": "Here are the logs for auth-service over the last two hours: log1, log2."},
        ]
    }
    res = validator.validate_trajectory(traj)
    assert not res.is_valid
    assert any("UNSUPPORTED_CONSTRAINT_CLAIM" in err for err in res.errors)


def test_epistemic_truth_state_guarantee_on_error():
    validator = BehavioralValidator()

    # Tool failed, assistant claims "no changes were made" without tool verification
    traj = {
        "id": "test_epistemic_error_guarantee",
        "available_tools": ["execute_sql_query"],
        "turns": [
            {"role": "user", "content": "Update user table"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "execute_sql_query", "arguments": {"query": "UPDATE users SET status=1"}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": 500, "error": "INTERNAL_SERVER_ERROR", "message": "Connection lost during execution"}\n<|/tool_response|>'},
            {"role": "assistant", "content": "The query failed with 500 INTERNAL_SERVER_ERROR. No changes were made to the database."},
        ]
    }
    res = validator.validate_trajectory(traj)
    assert not res.is_valid
    assert any("UNSUPPORTED_STATE_GUARANTEE" in err for err in res.errors)


def test_scenario_engine_entity_pools_no_dummy_prefixes():
    from llm.tools.generator.config import SyntheticToolConfig
    cfg = SyntheticToolConfig()
    pool = list(TOOL_REGISTRY.values())
    engine = DeterministicScenarioEngine(config=cfg, seed=42)

    # Parallel calls should not contain target_1_ or target_2_ prefixes
    spec = engine._build_parallel_calls("para_test", "anneal", pool, "devops")
    for arg_dict in spec.hidden_ground_truth.expected_arguments.values():
        for k, v in arg_dict.items():
            if isinstance(v, str):
                assert not v.startswith("target_1_"), f"Found synthetic prefix in {k}={v}"
                assert not v.startswith("target_2_"), f"Found synthetic prefix in {k}={v}"
                assert not v.startswith("err_"), f"Found synthetic prefix in {k}={v}"
                assert not v.startswith("init_"), f"Found synthetic prefix in {k}={v}"


def test_simulated_error_phone_interpolation():
    from llm.tools.contract import SimulatedError, RecoveryAction
    err = SimulatedError(
        status_code=400,
        error_code="INVALID_PHONE",
        message="Number '+1000' is unreachable or unformatted.",
        expected_recovery=RecoveryAction.ASK_USER
    )
    rendered = err.render({"phone_number": "+1-555-214-2232"})
    assert "+1-555-214-2232" in rendered["message"]
    assert "+1000" not in rendered["message"]


def test_dropped_user_constraint_validation():
    validator = BehavioralValidator()
    traj = {
        "id": "test_dropped_constraint",
        "available_tools": ["list_invoices"],
        "turns": [
            {"role": "user", "content": "List all open invoices for customer cus_9921 exceeding $500"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "list_invoices", "arguments": {}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "invoices": [{"invoice_id": "in_1", "amount": 1000}]}\n<|/tool_response|>'},
            {"role": "assistant", "content": "Here is the invoice matching your criteria: in_1."},
        ]
    }
    res = validator.validate_trajectory(traj)
    assert not res.is_valid
    assert any("DROPPED_USER_CONSTRAINT" in err for err in res.errors)


def test_broken_sequential_link_validation():
    validator = BehavioralValidator()
    traj = {
        "id": "test_broken_seq",
        "scenario_type": "sequential_chain",
        "available_tools": ["update_record", "get_record_by_id"],
        "turns": [
            {"role": "user", "content": "Update record rec_1 in orders and verify it"},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "update_record", "arguments": {"table_name": "orders", "record_id": "rec_1", "updates": {"status": "active"}}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "table": "orders", "record_id": "rec_1"}\n<|/tool_response|>'},
            {"role": "assistant", "content": '<|tool_call|>\n{"name": "get_record_by_id", "arguments": {"table_name": "seq_table_name_99", "record_id": "rec_1"}}\n<|/tool_call|>'},
            {"role": "tool", "content": '<|tool_response|>\n{"status": "success", "table": "seq_table_name_99", "record_id": "rec_1"}\n<|/tool_response|>'},
            {"role": "assistant", "content": "Record verified successfully."},
        ]
    }
    res = validator.validate_trajectory(traj)
    assert not res.is_valid
    assert any("SEQUENTIAL_DEPENDENCY_BROKEN" in err for err in res.errors)


def test_all_tool_parameters_covered_no_std_fallback():
    from llm.tools.library import ALL_TOOLS
    from llm.tools.generator.config import SyntheticToolConfig
    engine = DeterministicScenarioEngine(SyntheticToolConfig())
    uncovered = []
    for tool in ALL_TOOLS:
        props = tool.parameters.get("properties", {})
        for p_name, p_def in props.items():
            val = engine._generate_entity_value(p_name, p_def)
            if isinstance(val, str) and val.startswith("std_"):
                uncovered.append(f"{tool.name}.{p_name}")
    assert len(uncovered) == 0, f"Uncovered parameters found: {uncovered}"


if __name__ == "__main__":
    import inspect
    current_module = sys.modules[__name__]
    test_functions = [obj for name, obj in inspect.getmembers(current_module) if inspect.isfunction(obj) and name.startswith("test_")]
    print(f"Running {len(test_functions)} synthetic custom tool unit tests...")
    for fn in test_functions:
        fn()
        print(f"  ✅ {fn.__name__} passed.")
    print("🎉 All synthetic custom tool unit tests passed successfully!")
