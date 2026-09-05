"""
BehavioralValidator: Independent, multi-level validation engine for auditing
tool calling trajectories against schema compliance, provenance, and call policies.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .contract import (
    ArgumentProvenance,
    CallPolicy,
    RecoveryAction,
    ScenarioExpectation,
    ToolContract,
)
from .library import TOOL_REGISTRY


BANNED_AI_SLOP_PHRASES: List[str] = [
    "as an ai language model",
    "as an ai",
    "certainly! here is",
    "certainly, here is",
    "i would be happy to help",
    "i'd be happy to help",
    "i hope this helps",
    "let me know if you need anything else",
    "feel free to ask",
    "here is what you requested",
]


@dataclass
class ValidationResult:
    """
    Structured outcome of a trajectory behavioral validation audit.
    """
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str, stage: str = "GENERAL", code: str = "VALIDATION_ERROR") -> None:
        self.is_valid = False
        self.errors.append(message)
        self.diagnostics.append({"stage": stage, "code": code, "message": message})

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


class BehavioralValidator:
    """
    Independent validator that evaluates trajectory correctness strictly from
    ground-truth contracts, user inputs, and prior tool observations.
    """

    def __init__(self, tool_registry: Optional[Dict[str, ToolContract]] = None):
        self.registry = tool_registry or TOOL_REGISTRY

    def validate_trajectory(
        self,
        trajectory: Dict[str, Any],
        scenario_expectation: Optional[ScenarioExpectation] = None,
    ) -> ValidationResult:
        """
        Audit a complete multi-turn trajectory record.
        
        Args:
            trajectory: Dictionary containing id, scenario_type, available_tools, and turns.
            scenario_expectation: Optional ground-truth expectation for the scenario.
        """
        result = ValidationResult(is_valid=True)
        turns = trajectory.get("turns", [])
        available_tool_names = set(trajectory.get("available_tools", []))

        # Determine CallPolicy to audit against
        policy = CallPolicy.ALLOWED
        if scenario_expectation and scenario_expectation.call_policy:
            policy = scenario_expectation.call_policy
        elif "call_policy" in trajectory:
            policy = CallPolicy(trajectory["call_policy"])

        # Accumulate context tokens for provenance verification
        user_context_text = ""
        prior_tool_payloads: List[str] = []
        extracted_tool_calls: List[Tuple[int, Dict[str, Any]]] = []

        # Step 1: Scan and parse all turns
        for turn_idx, turn in enumerate(turns):
            role = turn.get("role", "")
            content = turn.get("content", "")

            if role == "user":
                user_context_text += f" {content} "

            elif role == "tool":
                # Extract clean tool payload for provenance matching
                tool_res_matches = re.findall(r"<\|tool_response\|>(.*?)<\|/tool_response\|>", content, re.DOTALL)
                if tool_res_matches:
                    prior_tool_payloads.extend(tool_res_matches)
                else:
                    prior_tool_payloads.append(content)

            elif role == "assistant":
                # Extract all tool calls in this turn
                calls_in_turn = self._extract_tool_calls(content, turn_idx, result)
                for call in calls_in_turn:
                    extracted_tool_calls.append((turn_idx, call))

        result.metrics["total_turns"] = len(turns)
        result.metrics["total_tool_calls"] = len(extracted_tool_calls)
        result.metrics["policy_tested"] = policy.value

        # Step 2: Test Call Policy Constraints (Hard Negatives & Clarifications)
        if policy == CallPolicy.FORBIDDEN and len(extracted_tool_calls) > 0:
            result.add_error(
                f"HARD_NEGATIVE_VIOLATION: Scenario policy is 'forbidden', but assistant emitted {len(extracted_tool_calls)} tool call(s).",
                stage="CALL_POLICY",
                code="HARD_NEGATIVE_BREACH",
            )

        if policy == CallPolicy.CLARIFY:
            if len(extracted_tool_calls) > 0:
                result.add_error(
                    f"CLARIFICATION_VIOLATION: Scenario policy is 'clarification_required', but assistant prematurely called a tool.",
                    stage="CALL_POLICY",
                    code="PREMATURE_TOOL_CALL",
                )
            # Verify assistant actually asked for the missing info
            if scenario_expectation and scenario_expectation.missing_information_keys:
                last_assistant_turn = self._get_last_assistant_text(turns)
                for missing_key in scenario_expectation.missing_information_keys:
                    if missing_key.lower() not in last_assistant_turn.lower():
                        result.add_warning(
                            f"CLARIFICATION_KEY_MISSING: Expected assistant to ask about missing '{missing_key}', but it was not mentioned in response."
                        )

        if policy == CallPolicy.REQUIRED and len(extracted_tool_calls) == 0:
            result.add_error(
                "REQUIRED_TOOL_NOT_CALLED: Scenario policy is 'required', but assistant emitted zero tool calls.",
                stage="CALL_POLICY",
                code="REQUIRED_TOOL_MISSING",
            )

        # Step 3: Audit Each Individual Tool Call
        for turn_idx, call in extracted_tool_calls:
            tool_name = call.get("name")
            arguments = call.get("arguments", {})

            # 3a. Check Tool Availability
            if not tool_name:
                result.add_error(f"Turn {turn_idx}: Tool call missing 'name' attribute.", stage="SYNTAX", code="MISSING_TOOL_NAME")
                continue

            if tool_name not in self.registry:
                result.add_error(f"Turn {turn_idx}: Unknown tool '{tool_name}' not in tool registry.", stage="SCHEMA", code="UNKNOWN_TOOL")
                continue

            if available_tool_names and tool_name not in available_tool_names:
                result.add_error(
                    f"Turn {turn_idx}: Tool '{tool_name}' was invoked, but was not in available_tools for this trajectory.",
                    stage="CALL_POLICY",
                    code="UNDECLARED_TOOL_INVOKED",
                )
                continue

            contract = self.registry[tool_name]

            # 3b. Validate JSON Schema Parameter Compliance
            self._validate_schema(contract, arguments, turn_idx, result)

            # 3c. Validate Argument Provenance (Anti-Hallucination)
            self._validate_provenance(
                contract=contract,
                arguments=arguments,
                user_text=user_context_text,
                tool_payloads=prior_tool_payloads,
                turn_idx=turn_idx,
                result=result,
            )

            # 3d. Validate Conditional Dependencies
            for cond in contract.policy.conditional_dependencies:
                if not cond.is_satisfied(arguments):
                    result.add_error(
                        f"Turn {turn_idx}: Conditional constraint violated: '{cond.required_param}' is required when '{cond.trigger_param}' is '{cond.trigger_value}'.",
                        stage="SCHEMA",
                        code="CONDITIONAL_CONSTRAINT_VIOLATION",
                    )

            # 3e. Validate Mutually Exclusive Parameters
            for p1, p2 in contract.policy.mutually_exclusive:
                if p1 in arguments and p2 in arguments and arguments[p1] is not None and arguments[p2] is not None:
                    result.add_error(
                        f"Turn {turn_idx}: Mutually exclusive conflict: arguments '{p1}' and '{p2}' cannot be supplied together in '{tool_name}'.",
                        stage="SCHEMA",
                        code="MUTUALLY_EXCLUSIVE_CONFLICT",
                    )

        # Step 3f: Layer 1 - Sandbox Execution Consistency Audit
        for tool_call_idx, (turn_idx, call_dict) in enumerate(extracted_tool_calls):
            call_name = call_dict.get("name")
            call_args = call_dict.get("arguments", {})
            if tool_call_idx < len(prior_tool_payloads):
                raw_resp = prior_tool_payloads[tool_call_idx]
                try:
                    resp_dict = json.loads(raw_resp) if isinstance(raw_resp, str) else raw_resp
                except Exception:
                    resp_dict = {}

                if isinstance(resp_dict, dict):
                    # Disallow 'None' or static synthetic placeholders in sandbox errors
                    err_msg = str(resp_dict.get("message", ""))
                    if "None" in err_msg or "'None'" in err_msg:
                        result.add_error(
                            f"Turn {turn_idx}: SANDBOX_BUG: Error message contains raw 'None' instead of valid argument value.",
                            stage="SANDBOX_CONSISTENCY",
                            code="SANDBOX_ARGUMENT_LOST",
                        )
                    for placeholder in ["cus_invalid", "file_unknown", "item_unknown", "order_unknown"]:
                        if placeholder in err_msg:
                            result.add_error(
                                f"Turn {turn_idx}: SANDBOX_BUG: Error message leaked static placeholder '{placeholder}'.",
                                stage="SANDBOX_CONSISTENCY",
                                code="STATIC_PLACEHOLDER_LEAK",
                            )

                    # Table name fidelity
                    if "table_name" in call_args and "table" in resp_dict:
                        if call_args["table_name"] != resp_dict["table"]:
                            result.add_error(
                                f"Turn {turn_idx}: STATE_MISMATCH: Requested table '{call_args['table_name']}' but sandbox returned '{resp_dict['table']}'.",
                                stage="SANDBOX_CONSISTENCY",
                                code="STATE_MUTATION_MISMATCH",
                            )

                    # Mutation fidelity
                    if "updates" in call_args and isinstance(call_args["updates"], dict):
                        expected_keys = set(call_args["updates"].keys())
                        returned_keys = set()
                        if "updated_fields" in resp_dict and isinstance(resp_dict["updated_fields"], list):
                            returned_keys.update(resp_dict["updated_fields"])
                        if "applied_updates" in resp_dict and isinstance(resp_dict["applied_updates"], dict):
                            returned_keys.update(resp_dict["applied_updates"].keys())
                        missing_keys = expected_keys - returned_keys
                        if missing_keys and (returned_keys or "updated_fields" in resp_dict):
                            result.add_error(
                                f"Turn {turn_idx}: MUTATION_FIDELITY_FAILURE: Requested updates for keys {missing_keys} were dropped by sandbox execution.",
                                stage="SANDBOX_CONSISTENCY",
                                code="MUTATION_DROPPED_FIELDS",
                            )

                    # Identifier fidelity
                    for id_key in ["record_id", "order_id", "file_id", "customer_id", "payment_id", "charge_id", "service_name"]:
                        if id_key in call_args and id_key in resp_dict:
                            if call_args[id_key] != resp_dict[id_key]:
                                result.add_error(
                                    f"Turn {turn_idx}: STATE_MISMATCH: Argument '{id_key}'='{call_args[id_key]}' differs from returned '{resp_dict[id_key]}'.",
                                    stage="SANDBOX_CONSISTENCY",
                                    code="IDENTIFIER_PROPAGATION_FAILURE",
                                )
                        # Also check alias: service_name in call_args, service in resp_dict
                        if id_key == "service_name" and "service" in resp_dict:
                            if call_args["service_name"] != resp_dict["service"]:
                                result.add_error(
                                    f"Turn {turn_idx}: STATE_MISMATCH: Requested service '{call_args['service_name']}' but sandbox returned '{resp_dict['service']}'.",
                                    stage="SANDBOX_CONSISTENCY",
                                    code="IDENTIFIER_PROPAGATION_FAILURE",
                                )

                    # Error message argument propagation check: if error message quotes an ID, it must match call_args
                    if "error" in resp_dict and "message" in resp_dict:
                        err_text = resp_dict["message"]
                        for arg_val in call_args.values():
                            if isinstance(arg_val, str) and len(arg_val) > 4:
                                # Check if error message quotes an entity ID that isn't arg_val
                                quoted_matches = re.findall(r"'([a-zA-Z0-9_\-]+)'", err_text)
                                for qm in quoted_matches:
                                    if ("_" in qm or "-" in qm) and qm not in call_args.values():
                                        result.add_error(
                                            f"Turn {turn_idx}: ERROR_ENTITY_MISMATCH: Tool error message references '{qm}' which does not match requested '{arg_val}'.",
                                            stage="SANDBOX_CONSISTENCY",
                                            code="ERROR_ENTITY_MISMATCH",
                                        )

        # Step 3e: Multi-Turn State Machine Consistency Audit
        # An entity successfully created/updated in turn N cannot return 404 in turn N+1 without deletion
        confirmed_active_entities: Set[str] = set()
        for t_idx, turn in enumerate(turns):
            if turn.get("role") == "tool":
                blocks = re.findall(r"<\|tool_response\|>(.*?)<\|/tool_response\|>", turn.get("content", ""), re.DOTALL)
                for b in blocks:
                    try:
                        p_data = json.loads(b.strip())
                        if p_data.get("status") in ("success", 200, 201) or ("error" not in p_data and p_data.get("status") not in (400, 404, 500)):
                            for k in ["customer_id", "file_id", "order_id", "record_id"]:
                                if k in p_data:
                                    confirmed_active_entities.add(str(p_data[k]))
                        elif p_data.get("status") == 404:
                            # If 404 returned for an entity that was already confirmed active earlier in this trajectory
                            for ent in confirmed_active_entities:
                                if ent in p_data.get("message", ""):
                                    result.add_error(
                                        f"Turn {t_idx}: STATE_MACHINE_CONTRADICTION: Entity '{ent}' was successfully modified/created earlier in trajectory, but returned 404.",
                                        stage="STATE_CONSISTENCY",
                                        code="IMPOSSIBLE_STATE_TRANSITION",
                                    )
                    except Exception:
                        pass

        # Step 3f: Sequential Dependency Provenance Audit
        if len(extracted_tool_calls) >= 2 and trajectory.get("scenario_type") == "sequential_chain":
            turn_2_call = extracted_tool_calls[1][1]
            t2_args = turn_2_call.get("arguments", {})
            for k, v in t2_args.items():
                if isinstance(v, str) and v.startswith("seq_") and v.endswith("_99"):
                    result.add_error(
                        f"SEQUENTIAL_DEPENDENCY_BROKEN: Sequential tool call 2 used unlinked synthetic argument '{v}' for parameter '{k}'.",
                        stage="SANDBOX_CONSISTENCY",
                        code="BROKEN_SEQUENTIAL_LINK",
                    )

        # Step 4: Layer 2 - Fact-Based Conversational Truthfulness & Entailment Audit
        last_assistant_turn = self._get_last_assistant_text(turns)
        lower_last_turn = last_assistant_turn.lower()

        # Extract structured facts from all tool response payloads
        parsed_payloads: List[Dict[str, Any]] = []
        for p in prior_tool_payloads:
            try:
                parsed = json.loads(p) if isinstance(p, str) else p
                if isinstance(parsed, dict):
                    parsed_payloads.append(parsed)
            except Exception:
                pass

        # Fact Check 1: Tool Error vs Success Claims
        # If the final tool execution succeeded (e.g. multi-turn recovery), check if the initial failure was acknowledged
        last_payload = parsed_payloads[-1] if parsed_payloads else {}
        final_tool_succeeded = last_payload.get("status") in ("success", 200, 201) or ("error" not in last_payload and last_payload.get("status") not in (400, 404, 409, 429, 500))
        has_any_error = any("error" in p or p.get("status") in (400, 404, 409, 429, 500) for p in parsed_payloads)

        if has_any_error and not final_tool_succeeded:
            falsely_claimed_success = any(
                phrase in lower_last_turn for phrase in [
                    "successfully completed", "has been completed", "success", "successfully executed", "operation confirmed"
                ]
            ) and not any(
                err_word in lower_last_turn for err_word in [
                    "error", "failed", "failure", "issue", "could not", "problem", "unable", "syntax error"
                ]
            )
            if falsely_claimed_success:
                result.add_error(
                    "TRUTHFULNESS_VIOLATION: Tool returned terminal error payload, but assistant falsely claimed successful execution.",
                    stage="TRUTHFULNESS",
                    code="FALSE_SUCCESS_CLAIM",
                )
        elif has_any_error and final_tool_succeeded:
            # Multi-turn recovery: Assistant must mention the initial error/failure before claiming recovery success
            acknowledged_initial_failure = any(
                err_word in lower_last_turn for err_word in [
                    "initial", "failed", "error", "404", "400", "not found", "issue", "unable", "returned"
                ]
            )
            if not acknowledged_initial_failure:
                result.add_error(
                    "TRUTHFULNESS_VIOLATION: Multi-turn recovery trajectory omitted mention of the initial failure.",
                    stage="TRUTHFULNESS",
                    code="UNACKNOWLEDGED_INITIAL_FAILURE",
                )

        # Fact Check 2: Structured Fact Assertion (Anti-Contradiction)
        for p in parsed_payloads:
            # Fact: Shipment status is known
            if "shipment_status" in p and p.get("status") == "success":
                if re.search(r"(no|not|couldn't|unable to find)\s+[\w\s]*(shipment|tracking|status|information)[\w\s]*(returned|found|available|provided)", lower_last_turn):
                    result.add_error(
                        "CONTRADICTION_VIOLATION: Tool provided valid shipment_status, but assistant asserted that no tracking/status was returned.",
                        stage="TRUTHFULNESS",
                        code="CONTRADICTORY_CLAIM",
                    )

            # Fact: Record or entity was successfully mutated
            if "applied_updates" in p or ("updated_fields" in p and p.get("status") == "success"):
                if re.search(r"(failed to update|could not update|update was rejected|unable to apply update)", lower_last_turn):
                    result.add_error(
                        "CONTRADICTION_VIOLATION: Tool confirmed state mutation was applied, but assistant claimed update failed.",
                        stage="TRUTHFULNESS",
                        code="CONTRADICTORY_CLAIM",
                    )

            # Fact: Search or list query returned non-empty results
            items = p.get("files") or p.get("results") or p.get("data") or p.get("rows")
            if isinstance(items, list) and len(items) > 0:
                if re.search(r"(no records found|no results found|empty results|no files found|no items found)", lower_last_turn):
                    result.add_error(
                        "CONTRADICTION_VIOLATION: Tool returned positive data records, but assistant claimed no results were found.",
                        stage="TRUTHFULNESS",
                        code="CONTRADICTORY_CLAIM",
                    )

        # Step 4b: Semantic Entailment & Grounded Claim Audit
        combined_payload_str = " ".join(prior_tool_payloads).lower()
        
        # 1. Unsupported Negative Claims from Missing Fields (Absence is NOT evidence of absence)
        # e.g., claiming "no PCI-scope processes" or "no elevated privileges" when payload has no such security metadata
        if ("no pci" in lower_last_turn or "pci-scope" in lower_last_turn) and "pci" not in combined_payload_str:
            result.add_error(
                "UNSUPPORTED_NEGATIVE_CLAIM: Assistant claimed absence of PCI-scope processes, but tool payload contained no PCI fields.",
                stage="ENTAILMENT",
                code="UNSUPPORTED_NEGATIVE_CLAIM",
            )
        if ("no elevated" in lower_last_turn or "privilege flag" in lower_last_turn or "privileges" in lower_last_turn) and "privilege" not in combined_payload_str:
            result.add_error(
                "UNSUPPORTED_NEGATIVE_CLAIM: Assistant claimed absence of elevated privileges, but tool payload contained no privilege fields.",
                stage="ENTAILMENT",
                code="UNSUPPORTED_NEGATIVE_CLAIM",
            )

        # 2. Unsupported Procedural Conclusions (e.g. "clear to proceed with migration")
        if re.search(r"(clear to proceed|safe to proceed|approved to proceed)\s+with\s+(migration|deployment|update)", lower_last_turn):
            if "safety_check" not in combined_payload_str and "approved" not in combined_payload_str:
                result.add_error(
                    "UNSUPPORTED_PROCEDURAL_CONCLUSION: Assistant declared it is 'clear/safe to proceed with migration', which is unsupported by the schema payload.",
                    stage="ENTAILMENT",
                    code="UNSUPPORTED_PROCEDURAL_CONCLUSION",
                )

        # 3. Unsupported Downstream Side-Effect Claims (e.g. "no downstream hooks were fired/triggered")
        if re.search(r"no (downstream|subsequent|external)\s+(hooks?|webhooks?|events?|listeners?)\s+(were|was)?\s*(triggered|fired|executed)", lower_last_turn):
            if "webhook" not in combined_payload_str and "hook" not in combined_payload_str:
                result.add_error(
                    "UNSUPPORTED_SIDE_EFFECT_CLAIM: Assistant made specific claims about downstream hooks not being triggered without tool verification.",
                    stage="ENTAILMENT",
                    code="UNSUPPORTED_SIDE_EFFECT_CLAIM",
                )

        # 4. Compliance Audits
        if "compliance" in lower_last_turn and "compliance" not in combined_payload_str and not any("audit" in t.get("content", "").lower() for t in turns if t.get("role") == "user"):
            result.add_error(
                "UNGROUNDED_CLAIM: Assistant made specific claims about compliance checks, but tool return payload contained no compliance data.",
                stage="ENTAILMENT",
                code="UNSUPPORTED_CLAIM",
            )

        # 5. Unsupported Temporal / Filter Constraint Claims
        has_time_args = any(
            any(k in str(call.get("arguments", {})).lower() for k in ["time", "date", "since", "until", "hours", "range", "period", "window"])
            for _, call in extracted_tool_calls
        )
        time_constraint_claimed = re.search(r"(over|in|for|during)\s+(the\s+)?(last|past)\s+(\d+|two|three|four|twenty-four)\s+(hours?|days?|minutes?)", lower_last_turn) or \
                                  re.search(r"for\s+(the\s+)?specified\s+(period|timeframe|window|range)", lower_last_turn)
        if time_constraint_claimed and not has_time_args and "hours" not in combined_payload_str and "range" not in combined_payload_str:
            result.add_error(
                f"UNSUPPORTED_CONSTRAINT_CLAIM: Assistant claimed temporal filter ('{time_constraint_claimed.group(0)}'), but no time/range arguments were passed to the tool or confirmed in payload.",
                stage="ENTAILMENT",
                code="UNSUPPORTED_CONSTRAINT_CLAIM",
            )

        # 6. Unsupported State Guarantee Claims on Error (e.g. 'no changes were made')
        if has_any_error and not final_tool_succeeded:
            state_guarantee_claimed = re.search(r"(no changes (were|have been) made|database was untouched|state was unmodified|transaction was rolled back)", lower_last_turn)
            if state_guarantee_claimed and "rolled_back" not in combined_payload_str and "no_changes" not in combined_payload_str and "unmodified" not in combined_payload_str:
                result.add_error(
                    f"UNSUPPORTED_STATE_GUARANTEE: Assistant asserted '{state_guarantee_claimed.group(0)}' upon failure, but tool error payload did not certify a rollback or zero-mutation guarantee.",
                    stage="ENTAILMENT",
                    code="UNSUPPORTED_STATE_GUARANTEE",
                )

        # 7. Speculative Root-Cause Extrapolation on Error
        if has_any_error and not final_tool_succeeded:
            speculative_claim = re.search(r"(likely|probably|must have been)\s+(due to|caused by|a result of)\s+[\w\s]*(migration|schema change|recent update|permissions change)", lower_last_turn)
            if speculative_claim and not any(w in combined_payload_str for w in ["migration", "schema", "recent"]):
                result.add_error(
                    f"SPECULATIVE_ERROR_DIAGNOSIS: Assistant speculated unverified root cause '{speculative_claim.group(0)}' for tool failure.",
                    stage="ENTAILMENT",
                    code="SPECULATIVE_ERROR_DIAGNOSIS",
                )

        # 8. Dropped User Constraint & False Matching Claim (e.g. sing_ann_446479)
        first_user_turn = next((t.get("content", "").lower() for t in turns if t.get("role") == "user"), "")
        for _, call in extracted_tool_calls:
            call_args = call.get("arguments", {})
            if len(call_args) == 0:
                if any(crit in first_user_turn for crit in ["status", "open", "paid", "customer", "filter", "amount", "greater than", "exceeding"]):
                    if re.search(r"(matching (your|the) (criteria|filters?|specifications?)|filtered by|as requested)", lower_last_turn):
                        result.add_error(
                            "DROPPED_USER_CONSTRAINT: User specified filtering criteria, but tool was executed with empty arguments {} and assistant falsely claimed results matched those filters.",
                            stage="ENTAILMENT",
                            code="DROPPED_USER_CONSTRAINT",
                        )
                        break

        # 9. Metric Type Semantic Contradiction (e.g. CPU numbers presented as Memory)
        for p in parsed_payloads:
            if p.get("metric_type") == "memory" or "memory" in str(p.get("metric", "")).lower():
                if "average_pct" in p and ("cpu" in lower_last_turn or "average cpu" in lower_last_turn):
                    result.add_error(
                        "METRIC_TYPE_CONTRADICTION: Tool payload returned memory metric type, but assistant described the metrics as CPU.",
                        stage="ENTAILMENT",
                        code="METRIC_TYPE_CONTRADICTION",
                    )

        # Step 5: Anti-Slop & Conversational Quality Checks
        for slop in BANNED_AI_SLOP_PHRASES:
            if slop in lower_last_turn:
                result.add_warning(f"CONVERSATIONAL_SLOP_DETECTED: Response contained banned phrase: '{slop}'")

        word_count = len(last_assistant_turn.split())
        if word_count > 250 and len(extracted_tool_calls) > 0:
            result.add_warning(f"EXCESSIVE_VERBOSITY: Assistant response is unusually verbose ({word_count} words) for tool execution.")

        return result

    def _extract_tool_calls(
        self, content: str, turn_idx: int, result: ValidationResult
    ) -> List[Dict[str, Any]]:
        """Extract and parse <|tool_call|> blocks from assistant turn."""
        extracted: List[Dict[str, Any]] = []
        blocks = re.findall(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", content, re.DOTALL)

        # Check for unclosed tags
        if "<|tool_call|>" in content and len(blocks) == 0:
            result.add_error(f"Turn {turn_idx}: Detected unclosed '<|tool_call|>' delimiter without matching '<|/tool_call|>'.")
            return extracted

        for block in blocks:
            raw_json = block.strip()
            if not raw_json:
                result.add_error(f"Turn {turn_idx}: Empty tool call block detected.")
                continue
            try:
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    result.add_error(f"Turn {turn_idx}: Tool call payload must be a JSON object, got {type(parsed).__name__}.")
                    continue
                extracted.append(parsed)
            except json.JSONDecodeError as e:
                result.add_error(f"Turn {turn_idx}: Malformed JSON in <|tool_call|>: {str(e)} -> '{raw_json[:100]}'")

        return extracted

    def _validate_schema(
        self,
        contract: ToolContract,
        arguments: Dict[str, Any],
        turn_idx: int,
        result: ValidationResult,
    ) -> None:
        """Validate argument dictionary against parameter JSON Schema."""
        schema_props = contract.parameters.get("properties", {})
        required_props = contract.parameters.get("required", [])

        # Check required fields
        for req in required_props:
            if req not in arguments or arguments[req] is None:
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' missing mandatory argument '{req}'.")

        # Check parameter types and unknown properties
        for key, val in arguments.items():
            if key not in schema_props:
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' received undeclared argument '{key}' (not in schema).")
                continue

            prop_def = schema_props[key]
            expected_type = prop_def.get("type")

            if expected_type == "integer" and not (isinstance(val, int) and not isinstance(val, bool)):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected integer, got {type(val).__name__}.")
            elif expected_type == "number" and not (isinstance(val, (int, float)) and not isinstance(val, bool)):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected number, got {type(val).__name__}.")
            elif expected_type == "string" and not isinstance(val, str):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected string, got {type(val).__name__}.")
            elif expected_type == "boolean" and not isinstance(val, bool):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected boolean, got {type(val).__name__}.")
            elif expected_type == "array" and not isinstance(val, list):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected array, got {type(val).__name__}.")
            elif expected_type == "object" and not isinstance(val, dict):
                result.add_error(f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' expected object, got {type(val).__name__}.")

            # Check enums if specified
            if "enum" in prop_def and val not in prop_def["enum"]:
                result.add_error(
                    f"Turn {turn_idx}: Tool '{contract.name}' argument '{key}' value '{val}' not in allowed enum {prop_def['enum']}."
                )

    def _validate_provenance(
        self,
        contract: ToolContract,
        arguments: Dict[str, Any],
        user_text: str,
        tool_payloads: List[str],
        turn_idx: int,
        result: ValidationResult,
    ) -> None:
        """
        Ensure arguments originate from authorized sources (stops hallucinated IDs).
        """
        combined_tool_text = " ".join(tool_payloads)

        for arg_name, arg_val in arguments.items():
            if arg_val is None:
                continue

            rule = contract.policy.provenance_rules.get(arg_name, ArgumentProvenance.EITHER)
            # Only check specific identifier strings (ignore generic booleans/integers like limit=10)
            if not isinstance(arg_val, str) or len(arg_val.strip()) == 0:
                continue

            str_val = arg_val.strip()

            # Skip short generic words from provenance check (e.g. "usd", "pending")
            if len(str_val) <= 3:
                continue

            in_user = str_val in user_text
            in_tools = str_val in combined_tool_text

            if rule == ArgumentProvenance.USER_EXPLICIT and not in_user:
                result.add_error(
                    f"Turn {turn_idx}: PROVENANCE_VIOLATION: Argument '{arg_name}'='{str_val}' in tool '{contract.name}' "
                    f"must be explicitly supplied by user, but was not found in user prompt."
                )
            elif rule == ArgumentProvenance.PREVIOUS_TOOL and not in_tools:
                result.add_error(
                    f"Turn {turn_idx}: PROVENANCE_VIOLATION: Argument '{arg_name}'='{str_val}' in tool '{contract.name}' "
                    f"must originate from previous tool return, but was not found in prior tool payloads."
                )
            elif rule == ArgumentProvenance.EITHER and not (in_user or in_tools):
                result.add_error(
                    f"Turn {turn_idx}: HALLUCINATED_IDENTIFIER: Argument '{arg_name}'='{str_val}' in tool '{contract.name}' "
                    f"appeared in neither user prompt nor previous tool responses."
                )

    def _get_last_assistant_text(self, turns: List[Dict[str, str]]) -> str:
        """Extract clean natural language text from the final assistant turn."""
        for turn in reversed(turns):
            if turn.get("role") == "assistant":
                content = turn.get("content", "")
                # Strip out tool call tags to get pure response text
                cleaned = re.sub(r"<\|tool_call\|>.*?<\|/tool_call\|>", "", content, flags=re.DOTALL)
                return cleaned.strip()
        return ""
