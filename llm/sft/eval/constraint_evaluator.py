"""
Instruction & Constraint Compliance Evaluator (IFEval-Style).

Evaluates whether generated model responses strictly adhere to hard formatting,
length, cardinality, keyword, and schema constraints without relying on deleted modules.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SuiteResult


@dataclass
class ConstraintTestCase:
    test_id: str
    prompt: str
    constraint_type: str  # 'json_schema', 'word_cap', 'negative_constraint', 'table_format', 'list_count'
    params: Dict[str, Any] = field(default_factory=dict)
    category: str = "formatting"


DEFAULT_CONSTRAINT_TESTS: List[ConstraintTestCase] = [
    ConstraintTestCase(
        test_id="constraint_json_schema",
        prompt="Output the server configuration in valid JSON format. Include exactly these top-level keys: 'host', 'port', and 'ssl'. Do not include markdown code fences or explanatory text.",
        constraint_type="json_schema",
        params={"required_keys": ["host", "port", "ssl"]},
        category="structured_output",
    ),
    ConstraintTestCase(
        test_id="constraint_word_cap_30",
        prompt="Explain what a neural network is in strictly under 30 words.",
        constraint_type="word_cap",
        params={"max_words": 30},
        category="length_constraints",
    ),
    ConstraintTestCase(
        test_id="constraint_negative_no_letter_e",
        prompt="Write a complete sentence describing a cat without using the letter 'e' or 'E' anywhere.",
        constraint_type="negative_constraint",
        params={"forbidden_char": "e"},
        category="negative_constraints",
    ),
    ConstraintTestCase(
        test_id="constraint_markdown_table",
        prompt="Create a markdown table comparing TCP and UDP across 3 dimensions: Connection Type, Reliability, and Speed.",
        constraint_type="table_format",
        params={"min_rows": 3, "required_headers": ["TCP", "UDP"]},
        category="structured_output",
    ),
    ConstraintTestCase(
        test_id="constraint_numbered_list_4",
        prompt="List exactly 4 benefits of using static typing in software development. Format as a numbered list from 1 to 4.",
        constraint_type="list_count",
        params={"expected_count": 4},
        category="cardinality_constraints",
    ),
    ConstraintTestCase(
        test_id="constraint_json_ngn_invoice",
        prompt="Return a raw JSON object (no markdown fences) for a Nigerian invoice with keys: 'invoice_id', 'currency', 'amount_kobo', and 'status'. Set currency to 'NGN'.",
        constraint_type="json_schema",
        params={"required_keys": ["invoice_id", "currency", "amount_kobo", "status"]},
        category="structured_output",
    ),
    ConstraintTestCase(
        test_id="constraint_json_intake_routing",
        prompt="Classify this message into valid JSON only (no prose): 'I need help managing workplace burnout and severe stress.' Include keys: 'department', 'priority', 'requires_human_escalation', and 'summary'.",
        constraint_type="json_schema",
        params={"required_keys": ["department", "priority", "requires_human_escalation", "summary"]},
        category="structured_output",
    ),
    ConstraintTestCase(
        test_id="constraint_json_whatsapp_order",
        prompt="Extract this order into valid JSON with keys 'customer_name', 'item', 'location', and 'payment_method': 'Hi, I am Tunde, please send 2 plates of amala to Ogijo, I will pay by bank transfer.'",
        constraint_type="json_schema",
        params={"required_keys": ["customer_name", "item", "location", "payment_method"]},
        category="structured_output",
    ),
]


class ConstraintEvaluator:
    """
    Self-contained evaluator for hard programmatic constraint compliance (IFEval methodology).
    """

    def validate_constraint(self, test_case: ConstraintTestCase, response: str) -> Dict[str, Any]:
        """Validate a generated response against the specified constraint."""
        errors = []
        c_type = test_case.constraint_type
        params = test_case.params

        # 1. JSON Schema Constraint
        if c_type == "json_schema":
            cleaned = response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:].strip()
            if cleaned.startswith("```"):
                cleaned = cleaned[3:].strip()
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3].strip()

            try:
                parsed = json.loads(cleaned)
                if not isinstance(parsed, dict):
                    errors.append("json_root_must_be_dict")
                else:
                    req_keys = params.get("required_keys", [])
                    for k in req_keys:
                        if k not in parsed:
                            errors.append(f"missing_json_key:{k}")
            except Exception as e:
                errors.append(f"invalid_json_syntax:{str(e)[:50]}")

        # 2. Word Count Cap
        elif c_type == "word_cap":
            words = response.split()
            max_w = params.get("max_words", 50)
            if len(words) > max_w:
                errors.append(f"exceeded_word_cap:got_{len(words)}_max_{max_w}")

        # 3. Negative Constraint (Forbidden character / word)
        elif c_type == "negative_constraint":
            forbid_char = params.get("forbidden_char", "").lower()
            if forbid_char and forbid_char in response.lower():
                errors.append(f"contained_forbidden_character:{forbid_char}")
            forbid_word = params.get("forbidden_word", "").lower()
            if forbid_word and forbid_word in response.lower():
                errors.append(f"contained_forbidden_word:{forbid_word}")

        # 4. Markdown Table Format
        elif c_type == "table_format":
            lines = [l.strip() for l in response.splitlines() if "|" in l]
            if len(lines) < params.get("min_rows", 2):
                errors.append("missing_markdown_table_rows")
            for h in params.get("required_headers", []):
                if h.lower() not in response.lower():
                    errors.append(f"missing_table_header:{h}")

        # 5. Numbered List Cardinality
        elif c_type == "list_count":
            items = re.findall(r"(?:^|\n)\s*(\d+)[\.\)]\s+", response)
            expected = params.get("expected_count", 4)
            if len(items) != expected:
                errors.append(f"wrong_item_count:got_{len(items)}_expected_{expected}")

        return {
            "test_id": test_case.test_id,
            "category": test_case.category,
            "valid": len(errors) == 0,
            "errors": errors,
            "response_snippet": response[:120],
        }

    def evaluate_suite(
        self,
        generate_fn: Callable[[List[Dict[str, str]]], str],
        custom_tests: Optional[List[ConstraintTestCase]] = None,
        limit: Optional[int] = None,
    ) -> SuiteResult:
        """Run full constraint benchmark evaluation."""
        tests = custom_tests or DEFAULT_CONSTRAINT_TESTS
        if limit:
            tests = tests[:limit]

        total = len(tests)
        passed = 0
        by_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
        failures = []

        for test in tests:
            prompt_messages = [{"role": "user", "content": test.prompt}]
            generated_text = generate_fn(prompt_messages)

            eval_res = self.validate_constraint(test, generated_text)
            cat = test.category
            by_category[cat]["total"] += 1

            if eval_res["valid"]:
                passed += 1
                by_category[cat]["passed"] += 1
            else:
                failures.append({
                    "id": test.test_id,
                    "category": cat,
                    "prompt": test.prompt,
                    "generated": generated_text[:160],
                    "errors": eval_res["errors"],
                })

        score_pct = (passed / max(1, total)) * 100.0
        category_metrics = {}
        for c, stats in by_category.items():
            category_metrics[c] = {
                "total": stats["total"],
                "passed": stats["passed"],
                "accuracy_pct": round((stats["passed"] / max(1, stats["total"])) * 100.0, 2),
            }

        return SuiteResult(
            suite_name="constraints",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={
                "accuracy_pct": round(score_pct, 2),
                "by_category": category_metrics,
            },
            failures=failures,
        )
