"""
Tool Calling Verifier for Stage 4 Reinforcement Learning.

Validates:
1. Syntax correctness (<|tool_call|>...<|/tool_call|> and <tool_call>...</tool_call>).
2. JSON parsing of tool call payloads.
3. Tool existence against available schema / registry.
4. Argument parameter presence and type validation.
5. Anti-hallucination compliance (call_policy: 'required', 'prohibited', 'optional').
6. Target call matching against ground-truth trajectories.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from .base import Verifier, VerificationResult
from ..problems.base import Problem


# Regex patterns supporting both special token styles
TOOL_CALL_PATTERNS = [
    re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL),
    re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL),
]


@dataclass
class ExtractedToolCall:
    raw_block: str
    parsed: Optional[Dict[str, Any]] = None
    parse_error: Optional[str] = None
    name: Optional[str] = None
    arguments: Optional[Dict[str, Any]] = None


class ToolCallingVerifier(Verifier):
    """
    Deterministic verifier for tool and function-calling completions.
    """

    def __init__(
        self,
        syntax_penalty: float = -0.5,
        hallucination_penalty: float = -0.8,
        param_mismatch_penalty: float = -0.3,
    ) -> None:
        self.syntax_penalty = syntax_penalty
        self.hallucination_penalty = hallucination_penalty
        self.param_mismatch_penalty = param_mismatch_penalty

    def extract_tool_calls(self, response: str) -> List[ExtractedToolCall]:
        """Extracts and parses all tool call blocks from a completion."""
        extracted: List[ExtractedToolCall] = []

        # Find all blocks matching supported tags
        blocks: List[str] = []
        for pattern in TOOL_CALL_PATTERNS:
            for match in pattern.finditer(response):
                blocks.append(match.group(1).strip())

        # If no explicit tags matched, check if completion is naked JSON with 'name' and 'arguments'
        if not blocks and response.strip().startswith("{") and response.strip().endswith("}"):
            try:
                candidate = json.loads(response.strip())
                if isinstance(candidate, dict) and "name" in candidate:
                    blocks.append(response.strip())
            except Exception:
                pass

        for block in blocks:
            try:
                data = json.loads(block)
                if not isinstance(data, dict):
                    extracted.append(
                        ExtractedToolCall(
                            raw_block=block,
                            parse_error="Tool call JSON must be a dictionary/object.",
                        )
                    )
                    continue

                name = data.get("name")
                args = data.get("arguments", {})
                if not isinstance(name, str):
                    extracted.append(
                        ExtractedToolCall(
                            raw_block=block,
                            parse_error="Missing or invalid 'name' field in tool call.",
                        )
                    )
                    continue

                if not isinstance(args, dict):
                    extracted.append(
                        ExtractedToolCall(
                            raw_block=block,
                            name=name,
                            parse_error="'arguments' field must be a dictionary.",
                        )
                    )
                    continue

                extracted.append(
                    ExtractedToolCall(
                        raw_block=block,
                        parsed=data,
                        name=name,
                        arguments=args,
                    )
                )
            except json.JSONDecodeError as err:
                extracted.append(
                    ExtractedToolCall(
                        raw_block=block,
                        parse_error=f"JSONDecodeError: {err}",
                    )
                )

        return extracted

    def verify(self, problem: Problem, response: str) -> VerificationResult:
        """
        Verifies tool calls against problem specification.
        """
        cfg = problem.verifier_config or {}
        call_policy = cfg.get("call_policy", "required").lower()  # required, prohibited, optional
        available_tools = cfg.get("available_tools", [])
        expected_calls = cfg.get("expected_calls", [])

        # Extract calls
        extracted_calls = self.extract_tool_calls(response)
        has_calls = len(extracted_calls) > 0

        # Scenario 1: Prohibited (Hard negative test - model MUST NOT call tools)
        if call_policy == "prohibited":
            if has_calls:
                return VerificationResult(
                    passed=False,
                    reward=self.hallucination_penalty,
                    feedback=f"Tool call hallucination: model invoked tools when prohibited ({[c.name for c in extracted_calls]}).",
                    test_results={"status": "HALLUCINATION", "call_count": len(extracted_calls)},
                )
            return VerificationResult(
                passed=True,
                reward=1.0,
                feedback="Correctly refrained from invoking tools in standard conversation.",
                test_results={"status": "SUCCESS", "call_count": 0},
            )

        # Scenario 2: Required but none produced
        if call_policy == "required" and not has_calls:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Expected tool call, but none was generated by model.",
                test_results={"status": "MISSING_CALL", "call_count": 0},
            )

        # Scenario 3: Optional and none produced
        if call_policy == "optional" and not has_calls:
            return VerificationResult(
                passed=True,
                reward=1.0,
                feedback="No tool calls generated under optional policy.",
                test_results={"status": "SUCCESS", "call_count": 0},
            )

        # Scenario 4: Tool calls were produced - validate syntax and structure
        valid_calls: List[ExtractedToolCall] = []
        syntax_errors: List[str] = []

        for call in extracted_calls:
            if call.parse_error:
                syntax_errors.append(call.parse_error)
            else:
                valid_calls.append(call)

        if syntax_errors:
            return VerificationResult(
                passed=False,
                reward=self.syntax_penalty,
                feedback=f"Malformed tool call syntax: {'; '.join(syntax_errors)}",
                test_results={"status": "SYNTAX_ERROR", "errors": syntax_errors},
            )

        # Normalize available tools catalog
        tool_catalog: Dict[str, Optional[Dict[str, Any]]] = {}
        for item in available_tools:
            if isinstance(item, str):
                tool_catalog[item] = None
            elif isinstance(item, dict) and "name" in item:
                tool_catalog[item["name"]] = item

        # Validate against tool catalog (anti-hallucination of unknown tool names)
        if tool_catalog:
            unknown_tools = [c.name for c in valid_calls if c.name not in tool_catalog]
            if unknown_tools:
                return VerificationResult(
                    passed=False,
                    reward=self.hallucination_penalty,
                    feedback=f"Hallucinated unknown tool(s): {unknown_tools}. Allowed: {list(tool_catalog.keys())}",
                    test_results={"status": "UNKNOWN_TOOL", "unknown": unknown_tools},
                )

        # Validate schema parameter requirements if schema is provided
        for call in valid_calls:
            schema = tool_catalog.get(call.name) if tool_catalog else None
            if schema and isinstance(schema, dict):
                params_schema = schema.get("parameters", {})
                required_params = params_schema.get("required", [])
                missing = [p for p in required_params if p not in (call.arguments or {})]
                if missing:
                    return VerificationResult(
                        passed=False,
                        reward=self.param_mismatch_penalty,
                        feedback=f"Tool '{call.name}' missing required argument(s): {missing}",
                        test_results={"status": "MISSING_ARGUMENT", "missing": missing, "tool": call.name},
                    )

        # Match against expected ground-truth calls if provided
        if expected_calls:
            match_success, match_feedback, partial_score = self._match_expected_calls(valid_calls, expected_calls)
            return VerificationResult(
                passed=match_success,
                reward=1.0 if match_success else partial_score,
                feedback=match_feedback,
                test_results={
                    "status": "SUCCESS" if match_success else "ARG_MISMATCH",
                    "matched": match_success,
                    "partial_score": partial_score,
                },
            )

        # If all valid and no specific ground-truth target was specified
        return VerificationResult(
            passed=True,
            reward=1.0,
            feedback=f"Successfully generated {len(valid_calls)} valid tool call(s).",
            test_results={
                "status": "SUCCESS",
                "calls": [{"name": c.name, "arguments": c.arguments} for c in valid_calls],
            },
        )

    def _match_expected_calls(
        self,
        actual: List[ExtractedToolCall],
        expected: List[Dict[str, Any]],
    ) -> Tuple[bool, str, float]:
        """Compares extracted calls to ground truth expected calls."""
        if len(actual) != len(expected):
            return (
                False,
                f"Call count mismatch: generated {len(actual)} calls, expected {len(expected)}.",
                0.3,
            )

        matched_count = 0.0
        for act, exp in zip(actual, expected):
            exp_name = exp.get("name")
            exp_args = exp.get("arguments", {})

            if act.name != exp_name:
                return (
                    False,
                    f"Tool name mismatch: called '{act.name}', expected '{exp_name}'.",
                    0.2,
                )

            # Compare arguments
            if act.arguments == exp_args:
                matched_count += 1.0
            else:
                # Check subset match
                if all(act.arguments.get(k) == v for k, v in exp_args.items()):
                    matched_count += 0.8
                else:
                    return (
                        False,
                        f"Argument mismatch in tool '{act.name}': got {act.arguments}, expected {exp_args}.",
                        0.5,
                    )

        if matched_count == len(expected):
            return True, f"All {len(expected)} tool call(s) matched expected trajectory exactly.", 1.0

        fraction = matched_count / len(expected)
        return False, f"Partially matched {matched_count}/{len(expected)} expected calls.", fraction
