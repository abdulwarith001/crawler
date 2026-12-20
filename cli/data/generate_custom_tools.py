#!/usr/bin/env python3
"""
CLI Production Orchestrator: Controlled Synthetic Tool Environment & Stateful Simulation.

Executes token-budgeted data generation across 50 enterprise tools:
1. Structural evaluation reservation before generation begins.
2. Deterministic scenario engine establishes hidden ground truth.
3. Linguistic realizer synthesizes natural human personas.
4. Stateful sandbox executes real mutations on WorldState.
5. Independent BehavioralValidator audits syntax, DAG provenance, truthfulness, and slop.
6. Rejection quarantine with granular telemetry.
7. Partitioning into Anneal (70%), SFT (20%), and Held-Out Eval (10%).
"""

import argparse
import concurrent.futures
from datetime import datetime
import hashlib
import itertools
import json
import logging
import os
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.tokenizer import Tokenizer
from llm.tools.contract import CallPolicy, ScenarioExpectation
from llm.tools.generator import (
    DeterministicScenarioEngine,
    LinguisticRealizer,
    OpenAICompatibleClient,
    StructuralPartition,
    SyntheticToolConfig,
    TrajectoryState,
    VisibleState,
    WorldState,
)
from llm.tools.validator import BehavioralValidator
from llm.tools.library import TOOL_REGISTRY

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _trajectory_fingerprint(record: Dict[str, Any]) -> str:
    """Compute a normalized SHA-256 fingerprint over trajectory turns for exact deduplication."""
    turns = record.get("turns", [])
    canonical = "\n".join(
        f"{t.get('role', '').strip()}:{str(t.get('content', '')).strip().lower()}"
        for t in turns
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_existing_fingerprints(paths: List[str]) -> set:
    """Pre-load trajectory SHA-256 fingerprints from existing JSONL files to prevent duplication."""
    seen = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    seen.add(_trajectory_fingerprint(rec))
                except Exception:
                    continue
    return seen


def select_split_target(
    accumulated_tokens: Dict[str, int],
    split_targets: Dict[str, int],
) -> str:
    """
    Select the next split ('anneal', 'sft', or 'eval') using lowest fill-fraction
    proportional balancing so all three splits populate from trajectory #1.
    """
    candidates = [
        s for s in ("anneal", "sft", "eval")
        if split_targets.get(s, 0) > 0 and accumulated_tokens.get(s, 0) < split_targets[s]
    ]
    if not candidates:
        return "anneal"
    return min(candidates, key=lambda s: accumulated_tokens.get(s, 0) / max(1, split_targets[s]))


def link_tool_arguments(
    tool_b,
    args_a: Dict[str, Any],
    res_a: Dict[str, Any],
    scenario_engine: DeterministicScenarioEngine,
) -> Dict[str, Any]:
    """Extract arguments for Tool B by linking from Tool A outputs, args, or domain pools with strict entity provenance."""
    args_b: Dict[str, Any] = {}
    if not tool_b:
        return args_b
    for req in tool_b.parameters.get("required", []):
        if req in res_a:
            args_b[req] = res_a[req]
        elif req == "customer_id":
            if "matches" in res_a and isinstance(res_a["matches"], list) and len(res_a["matches"]) > 0 and "customer_id" in res_a["matches"][0]:
                args_b[req] = res_a["matches"][0]["customer_id"]
            elif "customer" in res_a and isinstance(res_a["customer"], dict) and "customer_id" in res_a["customer"]:
                args_b[req] = res_a["customer"]["customer_id"]
            elif "customer_id" in args_a:
                args_b[req] = args_a["customer_id"]
            else:
                p_def = tool_b.parameters.get("properties", {}).get(req, {})
                args_b[req] = scenario_engine._generate_entity_value(req, p_def)
        elif req == "order_id":
            if "orders" in res_a and isinstance(res_a["orders"], list) and len(res_a["orders"]) > 0 and "order_id" in res_a["orders"][0]:
                args_b[req] = res_a["orders"][0]["order_id"]
            elif "order" in res_a and isinstance(res_a["order"], dict) and "order_id" in res_a["order"]:
                args_b[req] = res_a["order"]["order_id"]
            elif "order_id" in args_a:
                args_b[req] = args_a["order_id"]
            else:
                p_def = tool_b.parameters.get("properties", {}).get(req, {})
                args_b[req] = scenario_engine._generate_entity_value(req, p_def)
        elif req == "charge_id" and "payment_id" in res_a:
            args_b[req] = res_a["payment_id"]
        elif req == "payment_id" and "charge_id" in res_a:
            args_b[req] = res_a["charge_id"]
        elif req in ("table_name", "table") and ("table" in res_a or "table_name" in args_a):
            args_b[req] = res_a.get("table") or args_a.get("table_name")
        elif req in ("record_id", "id") and ("id" in res_a or "record_id" in res_a):
            args_b[req] = res_a.get("record_id") or res_a.get("id")
        elif req in args_a:
            args_b[req] = args_a[req]
        else:
            p_def = tool_b.parameters.get("properties", {}).get(req, {})
            args_b[req] = scenario_engine._generate_entity_value(req, p_def)
    return args_b


def main():
    parser = argparse.ArgumentParser(description="Production Controlled Synthetic Tool Generation Engine")
    parser.add_argument("--config", type=str, default="config/yaml/tools/custom_tool_generation.yaml", help="Path to YAML config")
    parser.add_argument("--target-tokens", type=int, default=None, help="Override target token budget")
    parser.add_argument("--max-trajectories", type=int, default=None, help="Max trajectories to generate (for test/dry-runs)")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name")
    parser.add_argument("--base-url", type=str, default=None, help="Override LLM base URL")

    parser.add_argument("--backend", type=str, default=None, help="Override LLM backend ('ollama' or 'groq')")
    parser.add_argument("--concurrency", type=int, default=6, help="Number of concurrent worker threads (default: 6)")
    parser.add_argument("--delay", type=float, default=0.0, help="Delay in seconds between requests per worker (default: 0.0s)")
    parser.add_argument("--append", action="store_true", help="Append to existing jsonl files instead of overwriting")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (use a new seed like 2027 for expansion runs)")
    parser.add_argument("--dedup-against", nargs="*", default=[], help="Existing JSONL file(s) to deduplicate newly generated trajectories against")

    cli_args = parser.parse_args()

    config_path = cli_args.config
    if not os.path.exists(config_path) and os.path.exists("config/yaml/custom_tool_generation.yaml"):
        config_path = "config/yaml/custom_tool_generation.yaml"

    config = SyntheticToolConfig.from_yaml(config_path)
    output_dir = cli_args.output_dir or config.output.output_dir
    if cli_args.output_dir:
        quarantine_dir = os.path.join(output_dir, "quarantine")
        manifest_path = os.path.join(output_dir, "manifest.json")
    else:
        quarantine_dir = config.output.quarantine_dir
        manifest_path = config.output.manifest_path
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(quarantine_dir, exist_ok=True)

    backend = cli_args.backend or config.llm_client.backend
    if cli_args.model:
        config.llm_client.model = cli_args.model
    if cli_args.base_url:
        config.llm_client.base_url = cli_args.base_url

    target_tokens = cli_args.target_tokens or config.generation.target_tokens
    max_trajectories = cli_args.max_trajectories

    print("=" * 80)
    print("      🏭 PRODUCTION STATEFUL SYNTHETIC TOOL GENERATION ENGINE")
    print("=" * 80)
    print(f"  Configuration File   : {cli_args.config}")
    print(f"  Output Directory     : {output_dir}")
    print(f"  Target Token Budget  : {target_tokens:,} tokens")
    if max_trajectories:
        print(f"  Trajectory Limit     : {max_trajectories:,} (Dry-Run Mode)")
    print(f"  LLM Teacher Backend  : {backend.upper()}")
    print(f"  Teacher Model        : {config.llm_client.model}")
    print(f"  Structural Eval Domain: {config.structural_splits.held_out_domains}")
    print("=" * 80)

    # Initialize Tokenizer for accurate token budgeting
    tokenizer_path = config.generation.tokenizer_path
    tok_file = os.path.join(tokenizer_path, "tokenizer.json") if os.path.isdir(tokenizer_path) else tokenizer_path
    if not os.path.exists(tok_file):
        print(f"❌ Error: Tokenizer file '{tok_file}' not found!", file=sys.stderr)
        sys.exit(1)
    from tokenizers import Tokenizer as FastTokenizer
    tok = FastTokenizer.from_file(tok_file)

    # Initialize Core Engine Components
    client = OpenAICompatibleClient.from_backend(
        backend=backend,
        model=config.llm_client.model,
        base_url=config.llm_client.base_url if backend == config.llm_client.backend else None,
        timeout=config.llm_client.timeout_seconds,
    )
    is_live = client.check_health()
    if is_live:
        print(f"  ✅ Teacher LLM connectivity verified ({backend.upper()}: {client.base_url})")
    else:
        print(f"  ⚠️ Warning: LLM endpoint unreachable at {client.base_url}")

    effective_seed = cli_args.seed if cli_args.seed is not None else config.generation.random_seed
    scenario_engine = DeterministicScenarioEngine(config=config, seed=effective_seed)
    realizer = LinguisticRealizer(client=client, config=config)
    validator = BehavioralValidator()

    # Load existing fingerprints for zero-duplication expansion runs
    dedup_paths = list(cli_args.dedup_against or [])
    if cli_args.append:
        dedup_paths.extend([
            os.path.join(output_dir, "anneal.jsonl"),
            os.path.join(output_dir, "sft.jsonl"),
            os.path.join(output_dir, "eval.jsonl"),
        ])
    seen_fingerprints = load_existing_fingerprints(dedup_paths)
    if seen_fingerprints:
        print(f"  🛡️  Deduplication Guard: Pre-loaded {len(seen_fingerprints):,} existing trajectory hashes (zero duplicates).")

    # Split targets
    ratios = config.structural_splits.split_ratios
    target_anneal_tokens = int(target_tokens * ratios.get("anneal", 0.70))
    target_sft_tokens = int(target_tokens * ratios.get("sft", 0.20))
    target_eval_tokens = int(target_tokens * ratios.get("eval", 0.10))
    split_targets = {
        "anneal": target_anneal_tokens,
        "sft": target_sft_tokens,
        "eval": target_eval_tokens,
    }

    accumulated_tokens = {"anneal": 0, "sft": 0, "eval": 0}
    accepted_counts = {"anneal": 0, "sft": 0, "eval": 0}
    scenario_counts: Dict[str, int] = {}
    domain_counts: Dict[str, int] = {}
    rejection_counts: Dict[str, int] = {}
    dedup_preloaded_count = len(seen_fingerprints)

    total_accepted_tokens = 0
    total_trajectories = 0
    total_attempts = 0

    if cli_args.append and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                prev_manifest = json.load(f)
            accumulated_tokens = prev_manifest.get("token_accounting", {}).get("splits", accumulated_tokens)
            total_accepted_tokens = prev_manifest.get("token_accounting", {}).get("total_verified_tokens", 0)
            accepted_counts = prev_manifest.get("trajectory_accounting", {}).get("splits", accepted_counts)
            total_trajectories = prev_manifest.get("trajectory_accounting", {}).get("total_accepted", 0)
            total_attempts = prev_manifest.get("trajectory_accounting", {}).get("total_attempts", 0)
            scenario_counts = prev_manifest.get("scenario_distribution", {})
            rejection_counts = prev_manifest.get("rejection_breakdown", {})
            print(f"🔄 Resuming from manifest: {total_accepted_tokens:,} tokens ({total_trajectories:,} trajectories) already verified.")
        except Exception as e:
            logger.warning(f"Could not load previous manifest state: {e}")

    file_mode = "a" if cli_args.append else "w"
    anneal_file = open(os.path.join(output_dir, "anneal.jsonl"), file_mode, encoding="utf-8")
    sft_file = open(os.path.join(output_dir, "sft.jsonl"), file_mode, encoding="utf-8")
    eval_file = open(os.path.join(output_dir, "eval.jsonl"), file_mode, encoding="utf-8")
    quarantine_file = open(os.path.join(quarantine_dir, "quarantine.jsonl"), file_mode, encoding="utf-8")

    file_map = {"anneal": anneal_file, "sft": sft_file, "eval": eval_file}
    start_time = time.time()
    initial_trajectories = total_trajectories

    concurrency = max(1, cli_args.concurrency)
    print(f"  ⚡ Running with Concurrency: {concurrency} parallel worker threads")
    print("\n⏳ Commencing token-budgeted stateful synthesis & behavioral auditing...\n")

    stop_event = threading.Event()
    state_lock = threading.Lock()
    engine_lock = threading.Lock()
    write_lock = threading.Lock()
    attempt_counter = itertools.count(total_attempts + 1)

    def worker_task(attempt_seed: int):
        nonlocal total_accepted_tokens, total_trajectories, total_attempts
        if stop_event.is_set():
            return

        with state_lock:
            split_target = select_split_target(accumulated_tokens, split_targets)

            with engine_lock:
                spec = scenario_engine.generate_scenario_spec(split_target=split_target)

        world = WorldState(seed=attempt_seed)
        visible = VisibleState(available_tools=[t.name for t in spec.available_tools])
        traj_state = TrajectoryState(hidden=spec.hidden_ground_truth, visible=visible, world=world)

        try:
            # 3. Phase 1: Realize User Prompt & Scenario Dispatch
            if spec.scenario_type == "hard_negative":
                user_prompt = spec.seed_entities.get("conceptual_question", "Explain technical architecture.")
                ans = spec.seed_entities.get("reference_answer", "Conceptual response.")
                traj_state.record_user_prompt(user_prompt, spec.seed_entities)
                traj_state.record_final_response(ans)
            else:
                user_prompt = realizer.realize_user_prompt(spec)
                traj_state.record_user_prompt(user_prompt, spec.seed_entities)

            # 4. Phase 2: Tool Calls & Stateful Execution
            if spec.scenario_type == "hard_negative":
                pass
            elif spec.scenario_type == "clarification":
                missing = spec.hidden_ground_truth.missing_param
                tool_name = spec.seed_entities.get("tool_name", "tool")
                clarif_resp = realizer.realize_clarification_response(spec, user_prompt, tool_name, missing)
                traj_state.record_final_response(clarif_resp)
            elif spec.scenario_type == "interactive_dialogue":
                pattern = spec.follow_up_entities.get("pattern", "clarification_resolution")
                if pattern == "goal_chaining":
                    tool_a_name = spec.hidden_ground_truth.expected_tools_ordered[0]
                    tool_b_name = spec.hidden_ground_truth.expected_tools_ordered[1]
                    args_a = spec.hidden_ground_truth.expected_arguments.get(tool_a_name, {})
                    status_a, res_a = world.execute(tool_a_name, args_a)
                    traj_state.record_tool_execution(tool_a_name, args_a, status_a, res_a)
                    resp_1 = realizer.realize_final_response(spec, user_prompt, tool_a_name, res_a)
                    traj_state.visible.append_turn("assistant", resp_1)

                    follow_up_prompt = realizer.realize_user_follow_up(
                        spec,
                        traj_state.visible.turns,
                        spec.follow_up_intent or f"Now perform {tool_b_name}",
                        {"action": tool_b_name, **res_a},
                    )
                    traj_state.visible.append_turn("user", follow_up_prompt)

                    tool_b = next((t for t in spec.available_tools if t.name == tool_b_name), None)
                    args_b = link_tool_arguments(tool_b, args_a, res_a, scenario_engine)
                    status_b, res_b = world.execute(tool_b_name, args_b)
                    traj_state.record_tool_execution(tool_b_name, args_b, status_b, res_b)

                    resp_2 = realizer.realize_final_response(spec, follow_up_prompt, tool_b_name, res_b)
                    traj_state.record_final_response(resp_2)
                else:
                    tool_name = spec.hidden_ground_truth.expected_tools_ordered[0]
                    missing = spec.hidden_ground_truth.missing_param
                    full_args = spec.hidden_ground_truth.expected_arguments.get(tool_name, {})

                    clarif_q = realizer.realize_clarification_response(spec, user_prompt, tool_name, missing)
                    traj_state.visible.append_turn("assistant", clarif_q)

                    follow_up_prompt = realizer.realize_user_follow_up(
                        spec,
                        traj_state.visible.turns,
                        spec.follow_up_intent or f"Provide {missing}",
                        {missing: full_args.get(missing)},
                    )
                    traj_state.visible.append_turn("user", follow_up_prompt)

                    status_code, payload = world.execute(tool_name, full_args)
                    traj_state.record_tool_execution(tool_name, full_args, status_code, payload)

                    final_resp = realizer.realize_final_response(spec, follow_up_prompt, tool_name, payload)
                    traj_state.record_final_response(final_resp)
            elif spec.scenario_type == "parallel_calls":
                tool1_name, tool2_name = spec.hidden_ground_truth.expected_tools_ordered
                args1 = spec.hidden_ground_truth.expected_arguments.get(tool1_name, {})
                args2 = spec.hidden_ground_truth.expected_arguments.get(tool2_name, {})
                status1, res1 = world.execute(tool1_name, args1)
                status2, res2 = world.execute(tool2_name, args2)
                call_content = (
                    f"<|tool_call|>\n{json.dumps({'name': tool1_name, 'arguments': args1})}\n<|/tool_call|>\n"
                    f"<|tool_call|>\n{json.dumps({'name': tool2_name, 'arguments': args2})}\n<|/tool_call|>"
                )
                res_content = (
                    f"<|tool_response|>\n{json.dumps(res1)}\n<|/tool_response|>\n"
                    f"<|tool_response|>\n{json.dumps(res2)}\n<|/tool_response|>"
                )
                traj_state.visible.append_turn("assistant", call_content)
                traj_state.visible.append_turn("tool", res_content)
                combined_res = {tool1_name: res1, tool2_name: res2}
                final_resp = realizer.realize_final_response(spec, user_prompt, f"{tool1_name} and {tool2_name}", combined_res)
                traj_state.record_final_response(final_resp)
            elif spec.scenario_type == "sequential_chain":
                tool_a_name, tool_b_name = spec.hidden_ground_truth.expected_tools_ordered
                args_a = spec.hidden_ground_truth.expected_arguments.get(tool_a_name, {})
                status_a, res_a = world.execute(tool_a_name, args_a)
                traj_state.record_tool_execution(tool_a_name, args_a, status_a, res_a)

                tool_b = next((t for t in spec.available_tools if t.name == tool_b_name), None)
                args_b = link_tool_arguments(tool_b, args_a, res_a, scenario_engine)
                status_b, res_b = world.execute(tool_b_name, args_b)
                traj_state.record_tool_execution(tool_b_name, args_b, status_b, res_b)

                combined_seq_res = {tool_a_name: res_a, tool_b_name: res_b}
                final_resp = realizer.realize_final_response(spec, user_prompt, f"{tool_a_name} then {tool_b_name}", combined_seq_res)
                traj_state.record_final_response(final_resp)
            elif spec.scenario_type == "failure_recovery":
                tool_name = spec.hidden_ground_truth.expected_tools_ordered[0]
                args = spec.hidden_ground_truth.expected_arguments.get(tool_name, {})
                err = spec.hidden_ground_truth.injected_error
                err_payload = err.render(args) if hasattr(err, "render") else {
                    "error": err.error_code, "status": err.status_code, "message": err.message
                }
                traj_state.record_tool_execution(tool_name, args, err.status_code, err_payload)

                tool_contract = TOOL_REGISTRY.get(tool_name)
                rec_edge = getattr(tool_contract, "recovery_edge", None) if tool_contract else None
                available_names = [t.name for t in spec.available_tools]

                if rec_edge and rec_edge.fallback_tool in available_names:
                    fb_tool = rec_edge.fallback_tool
                    fb_args = dict(rec_edge.fallback_args)
                    fb_status, fb_res = world.execute(fb_tool, fb_args)
                    traj_state.record_tool_execution(fb_tool, fb_args, fb_status, fb_res)

                    rec_args = dict(args)
                    rec_args[rec_edge.resolved_param] = rec_edge.recovered_id
                    rec_status, rec_res = world.execute(tool_name, rec_args)
                    traj_state.record_tool_execution(tool_name, rec_args, rec_status, rec_res)

                    rec_context = {
                        "initial_failure": {"tool": tool_name, "error": err_payload},
                        "recovery_step": {"tool": fb_tool, "result": fb_res},
                        "resolved_execution": {"tool": tool_name, "result": rec_res},
                    }
                    try:
                        final_resp = realizer.realize_final_response(
                            spec, user_prompt, f"{tool_name} (recovered via {fb_tool})", rec_context
                        )
                    except Exception:
                        final_resp = (
                            f"The initial attempt for `{args.get(rec_edge.resolved_param, 'target')}` returned {err.error_code} ({err_payload.get('message', '')}). "
                            f"I queried `{fb_tool}`, recovered active ID `{rec_edge.recovered_id}`, and completed the operation successfully."
                        )
                    traj_state.record_final_response(final_resp)
                    spec.hidden_ground_truth.expected_tools_ordered = [tool_name, fb_tool, tool_name]
                else:
                    final_resp = realizer.realize_final_response(spec, user_prompt, tool_name, err_payload)
                    traj_state.record_final_response(final_resp)
            else:
                tool_name = spec.hidden_ground_truth.expected_tools_ordered[0]
                args = spec.hidden_ground_truth.expected_arguments.get(tool_name, {})
                status_code, payload = world.execute(tool_name, args)
                traj_state.record_tool_execution(tool_name, args, status_code, payload)
                final_resp = realizer.realize_final_response(spec, user_prompt, tool_name, payload)
                traj_state.record_final_response(final_resp)

        except Exception as e:
            with write_lock:
                total_attempts += 1
                rejection_counts["SYNTHESIS_API_ERROR"] = rejection_counts.get("SYNTHESIS_API_ERROR", 0) + 1
            return

        candidate_dict = traj_state.to_dict()
        expectation = ScenarioExpectation(
            scenario_id=spec.scenario_id,
            scenario_type=spec.scenario_type,
            call_policy=spec.hidden_ground_truth.ground_truth_policy,
            expected_tools_ordered=spec.hidden_ground_truth.expected_tools_ordered,
        )
        validation = validator.validate_trajectory(candidate_dict, expectation)

        with write_lock:
            if stop_event.is_set():
                return
            total_attempts += 1
            if validation.is_valid:
                fp = _trajectory_fingerprint(candidate_dict)
                if fp in seen_fingerprints:
                    rejection_counts["DUPLICATE_TRAJECTORY"] = rejection_counts.get("DUPLICATE_TRAJECTORY", 0) + 1
                    return
                full_text = " ".join(t["content"] for t in candidate_dict["turns"])
                tokens = len(tok.encode(full_text).ids)
                if tokens <= config.generation.max_trajectory_tokens:
                    seen_fingerprints.add(fp)
                    target_file = file_map[split_target]
                    target_file.write(json.dumps(candidate_dict) + "\n")
                    target_file.flush()

                    accumulated_tokens[split_target] += tokens
                    accepted_counts[split_target] += 1
                    total_accepted_tokens += tokens
                    total_trajectories += 1
                    scenario_counts[spec.scenario_type] = scenario_counts.get(spec.scenario_type, 0) + 1
                    primary_tool_name = (
                        spec.hidden.expected_tools_ordered[0]
                        if spec.hidden.expected_tools_ordered
                        else (spec.available_tools[0].name if spec.available_tools else None)
                    )
                    primary_domain = (
                        TOOL_REGISTRY[primary_tool_name].domain
                        if primary_tool_name and primary_tool_name in TOOL_REGISTRY
                        else "general"
                    )
                    domain_counts[primary_domain] = domain_counts.get(primary_domain, 0) + 1

                    elapsed = time.time() - start_time
                    tok_s = int(total_accepted_tokens / max(1.0, elapsed))
                    print(
                        f"  ✨ Verified #{total_trajectories:04d} | Tokens: {total_accepted_tokens:,}/{target_tokens:,} "
                        f"({(total_accepted_tokens/target_tokens)*100:.1f}%) | Split: {split_target.upper()} | "
                        f"Type: {spec.scenario_type} | Speed: {tok_s:,} tok/s",
                        flush=True,
                    )

                    session_trajectories = total_trajectories - initial_trajectories
                    if max_trajectories and session_trajectories >= max_trajectories:
                        stop_event.set()
                    elif not max_trajectories and total_accepted_tokens >= target_tokens:
                        stop_event.set()
            else:
                for diag in validation.diagnostics:
                    code = diag.get("code", "UNKNOWN_ERROR")
                    rejection_counts[code] = rejection_counts.get(code, 0) + 1

                quarantine_entry = {
                    "scenario_id": spec.scenario_id,
                    "scenario_type": spec.scenario_type,
                    "split_target": split_target,
                    "diagnostics": validation.diagnostics,
                    "errors": validation.errors,
                    "trajectory": candidate_dict,
                    "timestamp": datetime.utcnow().isoformat(),
                }
                quarantine_file.write(json.dumps(quarantine_entry) + "\n")
                quarantine_file.flush()

        if cli_args.delay > 0:
            time.sleep(cli_args.delay)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = set()
            while not stop_event.is_set():
                while len(futures) < concurrency * 2 and not stop_event.is_set():
                    seed = next(attempt_counter)
                    futures.add(executor.submit(worker_task, seed))
                if not futures:
                    break
                done, futures = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:
                    try:
                        f.result()
                    except Exception as e:
                        logger.warning(f"Worker task error: {e}")
    finally:
        anneal_file.close()
        sft_file.close()
        eval_file.close()
        quarantine_file.close()

        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print("🎉 GENERATION & AUDITING COMPLETE!")
        print("=" * 80)
        print(f"  Total Verified Tokens       : {total_accepted_tokens:,}")
        print(f"  Total Verified Trajectories : {total_trajectories:,}")
        print(f"  Total Generation Attempts   : {total_attempts:,}")
        print(f"  Overall Acceptance Rate     : {(total_trajectories / max(1, total_attempts)) * 100:.1f}%")
        print(f"  Elapsed Time                : {elapsed:.1f}s")
        print("\nSplit Token Breakdown:")
        for spl, t_count in accumulated_tokens.items():
            print(f"  • {spl.upper():6s} : {t_count:,} tokens ({accepted_counts[spl]:,} trajectories)")

        print("\nScenario Distribution:")
        for sc, c in scenario_counts.items():
            pct = (c / max(1, total_trajectories)) * 100
            print(f"  • {sc:18s}: {c:,} ({pct:.1f}%)")

        print("\nRejection Breakdown by Failure Code:")
        for code, r_count in rejection_counts.items():
            print(f"  • {code:32s}: {r_count:,}")

        # Write Reproducibility Manifest
        total_rejections = max(0, total_attempts - total_trajectories)
        manifest = {
            "metadata": {
                "generated_at": datetime.utcnow().isoformat(),
                "config_file": cli_args.config,
                "backend": backend,
                "model": config.llm_client.model,
                "random_seed": effective_seed,
                "tokenizer_path": tokenizer_path,
                "dedup_preloaded_hashes": dedup_preloaded_count,
                "total_elapsed_seconds": round(elapsed, 2),
            },
            "token_accounting": {
                "target_tokens": target_tokens,
                "minimum_tokens": config.generation.minimum_tokens,
                "target_split_ratios": ratios,
                "total_verified_tokens": total_accepted_tokens,
                "splits": accumulated_tokens,
            },
            "trajectory_accounting": {
                "total_accepted": total_trajectories,
                "total_rejected": total_rejections,
                "total_attempts": total_attempts,
                "acceptance_rate": round(total_trajectories / max(1, total_attempts), 4),
                "rejection_rate": round(total_rejections / max(1, total_attempts), 4),
                "splits": accepted_counts,
            },
            "scenario_distribution": scenario_counts,
            "domain_distribution": domain_counts,
            "rejection_breakdown": rejection_counts,
            "files": {
                "anneal": os.path.join(output_dir, "anneal.jsonl"),
                "sft": os.path.join(output_dir, "sft.jsonl"),
                "eval": os.path.join(output_dir, "eval.jsonl"),
                "quarantine": os.path.join(quarantine_dir, "quarantine.jsonl"),
            },
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"\n📁 Manifest saved to: {manifest_path}")
        print("=" * 80)


if __name__ == "__main__":
    main()
