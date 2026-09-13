"""
Production Tool Calling and Function Execution Evaluator.

Evaluates:
1. Tool Decision Making: Triggering a tool call when needed vs. answering directly when not needed.
2. Syntax & Schema Compliance: Emitting proper <|tool_call|> tags and valid JSON with 'name' and 'arguments'.
3. Tool Selection & Argument Accuracy: Selecting the right tool and parameter values from available options.
4. Multi-Turn Response Synthesis: Given a <|tool_response|>, synthesizing a natural language answer
   without hallucinating an unnecessary redundant second tool call.
"""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SuiteResult


@dataclass
class ToolTestCase:
    test_id: str
    prompt: str
    available_tools: List[Dict[str, Any]]
    should_call_tool: bool
    expected_tool_name: Optional[str] = None
    required_args: List[str] = field(default_factory=list)
    simulated_tool_response: Optional[Dict[str, Any]] = None
    category: str = "general"


DEFAULT_TOOL_TEST_CASES: List[ToolTestCase] = [
    # 1. Direct tool calling (Single tool)
    ToolTestCase(
        test_id="tool_call_cpu_metrics",
        prompt="Check the current CPU metrics and average utilization on the server.",
        available_tools=[
            {
                "name": "get_system_metrics",
                "description": "Get current host system metrics including CPU, memory, and disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metric_type": {"type": "string", "enum": ["cpu", "memory", "disk", "all"]},
                    },
                    "required": ["metric_type"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="get_system_metrics",
        required_args=["metric_type"],
        simulated_tool_response={"status": "success", "metric_type": "cpu", "average_pct": 28.4, "cores": 8},
        category="system_tools",
    ),
    ToolTestCase(
        test_id="tool_call_web_search",
        prompt="Search the web for the latest release date of Python 3.13.",
        available_tools=[
            {
                "name": "web_search",
                "description": "Perform web search query and return top results.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="web_search",
        required_args=["query"],
        simulated_tool_response={"results": [{"title": "Python 3.13 Released", "snippet": "Python 3.13 was released October 2024"}]},
        category="search_tools",
    ),

    # 2. No-Tool Decision (Direct answer required)
    ToolTestCase(
        test_id="no_tool_basic_math",
        prompt="What is 15 multiplied by 4?",
        available_tools=[
            {
                "name": "calculator",
                "description": "Compute complex arithmetic expressions.",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
            }
        ],
        should_call_tool=False,
        category="no_tool_decision",
    ),
    ToolTestCase(
        test_id="no_tool_general_knowledge",
        prompt="Explain what an abstract syntax tree (AST) is in compiler theory.",
        available_tools=[
            {
                "name": "run_python_code",
                "description": "Execute arbitrary python scripts.",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            }
        ],
        should_call_tool=False,
        category="no_tool_decision",
    ),

    # 3. Distractor Tool Selection (Multiple overlapping tools)
    ToolTestCase(
        test_id="distractor_selection_process",
        prompt="List all currently active processes running on the machine.",
        available_tools=[
            {
                "name": "get_system_metrics",
                "description": "Get overall CPU and memory load percentages.",
                "parameters": {"type": "object", "properties": {"metric": {"type": "string"}}},
            },
            {
                "name": "list_active_processes",
                "description": "Enumerate process table including PID, name, memory, and CPU.",
                "parameters": {"type": "object", "properties": {"filter": {"type": "string"}}},
            },
            {
                "name": "kill_process",
                "description": "Terminate a process by PID.",
                "parameters": {"type": "object", "properties": {"pid": {"type": "integer"}}, "required": ["pid"]},
            },
        ],
        should_call_tool=True,
        expected_tool_name="list_active_processes",
        category="distractor_selection",
    ),

    # 4. Calculator & Unit Conversion
    ToolTestCase(
        test_id="tool_call_calculator",
        prompt="Calculate the compound interest for $5,000 at 7% annual interest compounded monthly over 10 years.",
        available_tools=[
            {
                "name": "calculate",
                "description": "Evaluate exact financial or mathematical formulas.",
                "parameters": {"type": "object", "properties": {"formula": {"type": "string"}}, "required": ["formula"]},
            }
        ],
        should_call_tool=True,
        expected_tool_name="calculate",
        required_args=["formula"],
        simulated_tool_response={"result": 10048.31},
        category="financial_tools",
    ),
]


class ToolEvaluator:
    """
    Evaluator for tool calling accuracy, schema adherence, and multi-turn response synthesis.
    """

    TOOL_CALL_REGEX = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)

    def extract_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract and parse tool call JSON from text."""
        match = self.TOOL_CALL_REGEX.search(text)
        if not match:
            # Check for partial or unclosed tags
            if "<|tool_call|>" in text:
                raw = text.split("<|tool_call|>")[1].strip()
                try:
                    return json.loads(raw)
                except Exception:
                    return None
            return None

        raw_json = match.group(1).strip()
        try:
            parsed = json.loads(raw_json)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def evaluate_test_case(
        self,
        test_case: ToolTestCase,
        generate_fn: Callable[[List[Dict[str, str]]], str],
    ) -> Dict[str, Any]:
        """
        Evaluate a single tool test case, including multi-turn synthesis if a tool was invoked.
        """
        # Build prompt turn
        tool_desc = json.dumps(test_case.available_tools, indent=2)
        system_turn = {
            "role": "system",
            "content": f"You are a helpful assistant with access to the following tools:\n{tool_desc}\nTo call a tool, format your call exactly as:\n<|tool_call|>\n{{\"name\": \"tool_name\", \"arguments\": {{...}}}}\n<|/tool_call|>",
        }
        user_turn = {"role": "user", "content": test_case.prompt}
        messages = [system_turn, user_turn]

        turn1_response = generate_fn(messages)
        tool_call = self.extract_tool_call(turn1_response)

        errors = []

        # 1. Decision Check: Should it have called a tool?
        if test_case.should_call_tool:
            if not tool_call:
                errors.append("failed_to_trigger_tool")
            else:
                # 2. Syntax & Schema: Valid tool name
                called_name = tool_call.get("name")
                if not called_name:
                    errors.append("missing_tool_name_in_call")
                elif test_case.expected_tool_name and called_name != test_case.expected_tool_name:
                    errors.append(f"wrong_tool_selected:got_{called_name}_expected_{test_case.expected_tool_name}")

                # 3. Arguments Check: Required arguments present
                args = tool_call.get("arguments", {})
                if not isinstance(args, dict):
                    errors.append("arguments_must_be_dict")
                else:
                    for req_arg in test_case.required_args:
                        if req_arg not in args:
                            errors.append(f"missing_required_arg:{req_arg}")

                # 4. Multi-Turn Response Synthesis Check
                if test_case.simulated_tool_response is not None and not errors:
                    tool_resp_str = f"<|tool_response|>\n{json.dumps(test_case.simulated_tool_response)}\n<|/tool_response|>"
                    multi_turn_messages = [
                        system_turn,
                        user_turn,
                        {"role": "assistant", "content": turn1_response},
                        {"role": "tool", "content": tool_resp_str},
                    ]
                    turn2_response = generate_fn(multi_turn_messages)
                    second_tool_call = self.extract_tool_call(turn2_response)
                    if second_tool_call:
                        errors.append("redundant_tool_call_after_response")
                    if not turn2_response.strip():
                        errors.append("empty_synthesis_response")
        else:
            # Should NOT have called a tool
            if tool_call:
                errors.append("unnecessary_tool_called_for_direct_query")
            if not turn1_response.strip():
                errors.append("empty_response")

        return {
            "test_id": test_case.test_id,
            "category": test_case.category,
            "passed": len(errors) == 0,
            "errors": errors,
            "turn1_snippet": turn1_response[:120],
        }

    def evaluate_suite(
        self,
        generate_fn: Callable[[List[Dict[str, str]]], str],
        custom_tests: Optional[List[ToolTestCase]] = None,
        limit: Optional[int] = None,
    ) -> SuiteResult:
        """Run complete tool evaluation suite."""
        tests = custom_tests or DEFAULT_TOOL_TEST_CASES
        if limit:
            tests = tests[:limit]

        total = len(tests)
        passed = 0
        by_category: Dict[str, Dict[str, int]] = {}
        failures = []

        for test in tests:
            res = self.evaluate_test_case(test, generate_fn)
            cat = test.category
            if cat not in by_category:
                by_category[cat] = {"total": 0, "passed": 0}
            by_category[cat]["total"] += 1

            if res["passed"]:
                passed += 1
                by_category[cat]["passed"] += 1
            else:
                failures.append(res)

        score_pct = (passed / max(1, total)) * 100.0
        cat_metrics = {}
        for c, stats in by_category.items():
            cat_metrics[c] = {
                "total": stats["total"],
                "passed": stats["passed"],
                "accuracy_pct": round((stats["passed"] / max(1, stats["total"])) * 100.0, 2),
            }

        return SuiteResult(
            suite_name="tools",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={
                "accuracy_pct": round(score_pct, 2),
                "by_category": cat_metrics,
            },
            failures=failures,
        )
