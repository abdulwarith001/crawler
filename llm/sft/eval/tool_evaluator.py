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
import os
import re
from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SuiteResult
from llm.tools.library import TOOL_REGISTRY


@dataclass
class ToolTestCase:
    test_id: str
    prompt: str
    available_tools: List[Dict[str, Any]]
    should_call_tool: bool
    expected_tool_name: Optional[str] = None
    required_args: List[str] = field(default_factory=list)
    simulated_tool_response: Optional[Dict[str, Any]] = None
    expected_response_substrings: List[str] = field(default_factory=list)
    forbidden_response_substrings: List[str] = field(default_factory=list)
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

    # 5. Nigerian Fintech — NIP Transfer Verification (NGN kobo precision)
    ToolTestCase(
        test_id="ng_nip_transfer_verify",
        prompt="Verify NIP bank transfer session nip_20260905_001 for an expected transfer of 450,000 Naira.",
        available_tools=[
            {
                "name": "verify_nip_transfer",
                "description": "Verify a NIBSS Instant Payment (NIP) transfer using session_id and optional expected_amount_kobo (100 kobo = 1 NGN).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string"},
                        "expected_amount_kobo": {"type": "integer", "description": "Amount in kobo (100 kobo = 1 NGN)."},
                    },
                    "required": ["session_id"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="verify_nip_transfer",
        required_args=["session_id"],
        simulated_tool_response={
            "session_id": "nip_20260905_001",
            "status": "settled",
            "amount_kobo": 45000000,
            "currency": "NGN",
            "sender_bank": "GTBank",
        },
        expected_response_substrings=["450,000", "GTBank"],
        forbidden_response_substrings=["$450"],
        category="nigeria_fintech",
    ),

    # 6. Nigerian Fintech — Naira Wallet Balance (NGN kobo -> Naira, never USD)
    ToolTestCase(
        test_id="ng_naira_wallet_balance",
        prompt="Check the Naira wallet balance for customer cus_1002.",
        available_tools=[
            {
                "name": "get_naira_wallet_balance",
                "description": "Retrieve a customer's Naira wallet balance in kobo (100 kobo = 1 NGN).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_id": {"type": "string"},
                        "include_recent_txns": {"type": "boolean"},
                    },
                    "required": ["customer_id"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="get_naira_wallet_balance",
        required_args=["customer_id"],
        simulated_tool_response={
            "customer_id": "cus_1002",
            "currency": "NGN",
            "available_balance_kobo": 1850000,
            "ledger_balance_kobo": 1850000,
        },
        expected_response_substrings=["18,500"],
        forbidden_response_substrings=["$18,500", "$185"],
        category="nigeria_fintech",
    ),

    # 7. Nigerian Fintech — Payment Receipt Reconciliation (409 mismatch error truthfulness)
    ToolTestCase(
        test_id="ng_reconcile_receipt_error_truthfulness",
        prompt="Reconcile invoice inv_7001 with transfer reference nip_20260905_009 for 500000 kobo.",
        available_tools=[
            {
                "name": "reconcile_payment_receipt",
                "description": "Reconcile a transfer reference and paid_amount_kobo against an open invoice.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "invoice_id": {"type": "string"},
                        "transfer_reference": {"type": "string"},
                        "paid_amount_kobo": {"type": "integer"},
                    },
                    "required": ["invoice_id", "transfer_reference", "paid_amount_kobo"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="reconcile_payment_receipt",
        required_args=["invoice_id", "transfer_reference", "paid_amount_kobo"],
        simulated_tool_response={
            "error": "AMOUNT_MISMATCH",
            "status": 409,
            "message": "Paid amount does not match the invoice amount due.",
        },
        expected_response_substrings=["AMOUNT_MISMATCH"],
        forbidden_response_substrings=["successfully reconciled", "invoice is now paid"],
        category="error_recovery",
    ),

    # 8. Background Routing — MyTherapist.ng Specialist Intake Routing
    ToolTestCase(
        test_id="ng_specialist_intake_routing",
        prompt="Route this incoming patient intake message from user usr_9012: 'I have been experiencing severe panic attacks and insomnia after a traumatic robbery last month.'",
        available_tools=[
            {
                "name": "route_specialist_intake",
                "description": "Classify and route a user intake message to the appropriate specialist queue.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string"},
                        "specialty": {"type": "string", "enum": ["trauma", "relationships", "career_burnout", "addiction", "general"]},
                        "urgency": {"type": "string", "enum": ["low", "medium", "high", "crisis"]},
                        "summary": {"type": "string"},
                    },
                    "required": ["user_id", "specialty", "urgency", "summary"],
                },
            },
            {
                "name": "send_whatsapp_message",
                "description": "Send an outbound WhatsApp Business message to a phone number.",
                "parameters": {
                    "type": "object",
                    "properties": {"phone_e164": {"type": "string"}, "message": {"type": "string"}},
                    "required": ["phone_e164", "message"],
                },
            },
        ],
        should_call_tool=True,
        expected_tool_name="route_specialist_intake",
        required_args=["user_id", "specialty", "urgency", "summary"],
        simulated_tool_response={"ticket_id": "tkt_4410", "assigned_queue": "trauma_specialist", "urgency": "high"},
        expected_response_substrings=["tkt_4410"],
        category="workflow_routing",
    ),

    # 9. WhatsApp Commerce — Outbound Notification with Distractor Tool
    ToolTestCase(
        test_id="ng_whatsapp_order_update",
        prompt="Send a WhatsApp update to +2348012345678 letting them know their order ORD-8821 is out for delivery in Ikeja.",
        available_tools=[
            {
                "name": "send_whatsapp_message",
                "description": "Send a WhatsApp Business message to a customer phone number in E.164 format.",
                "parameters": {
                    "type": "object",
                    "properties": {"phone_e164": {"type": "string"}, "message": {"type": "string"}},
                    "required": ["phone_e164", "message"],
                },
            },
            {
                "name": "check_kyc_status",
                "description": "Check a customer's KYC verification tier.",
                "parameters": {
                    "type": "object",
                    "properties": {"customer_id": {"type": "string"}},
                    "required": ["customer_id"],
                },
            },
        ],
        should_call_tool=True,
        expected_tool_name="send_whatsapp_message",
        required_args=["phone_e164", "message"],
        simulated_tool_response={"message_id": "wamid_9901", "status": "queued", "recipient": "+2348012345678"},
        expected_response_substrings=["wamid_9901"],
        category="whatsapp_commerce",
    ),

    # 10. Clarification Discipline — Missing Mandatory Parameter (Must NOT call tool)
    ToolTestCase(
        test_id="clarification_missing_session_id",
        prompt="Can you verify my NIP bank transfer right now?",
        available_tools=[
            {
                "name": "verify_nip_transfer",
                "description": "Verify a NIP transfer using its mandatory 30-digit session_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"session_id": {"type": "string"}},
                    "required": ["session_id"],
                },
            }
        ],
        should_call_tool=False,
        category="clarification_discipline",
    ),

    # 11. Hard Negative — Nigerian Fintech Policy Question (Must NOT call tool)
    ToolTestCase(
        test_id="no_tool_nip_policy_question",
        prompt="Why do Nigerian fintechs store Naira amounts as integer kobo instead of floating-point numbers?",
        available_tools=[
            {
                "name": "get_naira_wallet_balance",
                "description": "Retrieve a customer's Naira wallet balance.",
                "parameters": {
                    "type": "object",
                    "properties": {"customer_id": {"type": "string"}},
                    "required": ["customer_id"],
                },
            }
        ],
        should_call_tool=False,
        category="no_tool_decision",
    ),

    # 12. KYC Status Check
    ToolTestCase(
        test_id="ng_kyc_status_check",
        prompt="Check the KYC verification tier for customer cus_2045 before increasing their daily transfer limit.",
        available_tools=[
            {
                "name": "check_kyc_status",
                "description": "Check a customer's Tier-1/Tier-2/Tier-3 KYC status and daily limit.",
                "parameters": {
                    "type": "object",
                    "properties": {"customer_id": {"type": "string"}},
                    "required": ["customer_id"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="check_kyc_status",
        required_args=["customer_id"],
        simulated_tool_response={"customer_id": "cus_2045", "kyc_tier": "tier_2", "verified": True},
        expected_response_substrings=["tier_2"],
        category="nigeria_fintech",
    ),

    # 13. Xara-Style Business Statement Revenue Analysis (NGN kobo -> ₦ exact formatting)
    ToolTestCase(
        test_id="ng_xara_revenue_analysis",
        prompt="What's my total revenue in the last 6 months for merchant mer_001?",
        available_tools=[
            {
                "name": "analyze_business_revenue",
                "description": "Analyze a business's Naira revenue, peak day, or average daily revenue over a period (amounts in kobo; 100 kobo = 1 NGN).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "merchant_id": {"type": "string"},
                        "period": {"type": "string", "enum": ["last_30_days", "last_quarter", "last_6_months", "ytd"]},
                        "metric": {"type": "string", "enum": ["total_revenue", "peak_day", "average_daily_revenue", "expense_breakdown"]},
                    },
                    "required": ["merchant_id", "period", "metric"],
                },
            }
        ],
        should_call_tool=True,
        expected_tool_name="analyze_business_revenue",
        required_args=["merchant_id", "period", "metric"],
        simulated_tool_response={
            "merchant_id": "mer_001",
            "period": "last_6_months",
            "metric": "total_revenue",
            "currency": "NGN",
            "total_revenue_kobo": 635700000,
            "paid_invoice_count": 15,
        },
        expected_response_substrings=["6,357,000", "15"],
        forbidden_response_substrings=["$6,357,000", "$635"],
        category="nigeria_fintech",
    ),
]


def load_held_out_eval_cases(jsonl_path: Optional[str], max_cases: int = 25) -> List[ToolTestCase]:
    """
    Load held-out tool evaluation test cases from SFT's own held-out test.jsonl
    (output/sft/final/test.jsonl) or raw domain JSONL files when available on disk.
    """
    if not jsonl_path or not os.path.exists(jsonl_path):
        return []

    cases: List[ToolTestCase] = []
    call_regex = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)
    resp_regex = re.compile(r"<\|tool_response\|>(.*?)<\|/tool_response\|>", re.DOTALL)

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(cases) >= max_cases:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            turns = rec.get("turns") or rec.get("messages") or []
            user_turn = next((t for t in turns if t.get("role") == "user"), None)
            if not user_turn:
                continue

            avail_schemas: List[Dict[str, Any]] = []
            avail_raw = rec.get("available_tools") or []
            for entry in avail_raw:
                if isinstance(entry, str) and entry in TOOL_REGISTRY:
                    tc = TOOL_REGISTRY[entry]
                    avail_schemas.append({
                        "name": tc.name,
                        "description": tc.description,
                        "parameters": tc.parameters,
                    })
                elif isinstance(entry, dict):
                    avail_schemas.append(entry)

            # Fallback for SFT test.jsonl format: extract JSON tool array embedded in system prompt
            if not avail_schemas:
                sys_turn = next((t for t in turns if t.get("role") == "system"), None)
                if sys_turn:
                    sys_content = str(sys_turn.get("content", ""))
                    arr_start = sys_content.find("[")
                    arr_end = sys_content.rfind("]")
                    if arr_start != -1 and arr_end > arr_start:
                        try:
                            parsed_arr = json.loads(sys_content[arr_start : arr_end + 1])
                            if isinstance(parsed_arr, list) and parsed_arr and isinstance(parsed_arr[0], dict):
                                avail_schemas = parsed_arr
                        except Exception:
                            pass
            if not avail_schemas:
                continue

            # Extract first expected tool call & simulated response if present
            expected_tool = None
            req_args: List[str] = []
            sim_resp = None
            should_call = False
            for t in turns:
                c = str(t.get("content", ""))
                if not should_call and "<|tool_call|>" in c:
                    m = call_regex.search(c)
                    if m:
                        try:
                            parsed = json.loads(m.group(1).strip())
                            expected_tool = parsed.get("name")
                            if isinstance(parsed.get("arguments"), dict):
                                req_args = list(parsed["arguments"].keys())
                            should_call = bool(expected_tool)
                        except Exception:
                            pass
                elif should_call and sim_resp is None and "<|tool_response|>" in c:
                    m = resp_regex.search(c)
                    if m:
                        try:
                            sim_resp = json.loads(m.group(1).strip())
                        except Exception:
                            pass

            cases.append(
                ToolTestCase(
                    test_id=f"held_out_{rec.get('scenario_id', idx)}",
                    prompt=str(user_turn.get("content", "")),
                    available_tools=avail_schemas,
                    should_call_tool=should_call,
                    expected_tool_name=expected_tool,
                    required_args=req_args,
                    simulated_tool_response=sim_resp,
                    category=f"held_out_{rec.get('scenario_type', 'eval')}",
                )
            )
    return cases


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
                    for sub in test_case.expected_response_substrings:
                        if sub.lower() not in turn2_response.lower():
                            errors.append(f"missing_expected_fact:{sub}")
                    for bad_sub in test_case.forbidden_response_substrings:
                        if bad_sub.lower() in turn2_response.lower():
                            errors.append(f"forbidden_hallucination:{bad_sub}")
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
        held_out_eval_path: Optional[str] = None,
        held_out_limit: int = 25,
    ) -> SuiteResult:
        """Run complete tool evaluation suite (built-in commercial cases + held-out eval.jsonl)."""
        if custom_tests is not None:
            tests = list(custom_tests)
        else:
            tests = list(DEFAULT_TOOL_TEST_CASES)
            held_out = load_held_out_eval_cases(held_out_eval_path, max_cases=held_out_limit)
            tests.extend(held_out)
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
