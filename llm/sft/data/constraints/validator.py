"""Hard validators for synthetic constraint SFT records.

The validator is intentionally conservative: if a constraint cannot be
verified deterministically, the example is rejected rather than accepted.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Dict, Iterable, List

from .models import ExampleRecord, ValidationResult


class ConstraintValidator:
    VALID_ROLES = {"system", "user", "assistant"}

    def validate_record(self, record: ExampleRecord) -> ValidationResult:
        errors: List[str] = []
        messages = record.messages

        if not messages:
            errors.append("empty_messages")
            return ValidationResult(False, errors)

        if any(m.get("role") not in self.VALID_ROLES for m in messages):
            errors.append("invalid_role")

        if any(not isinstance(m.get("content"), str) or not m["content"].strip()
               for m in messages):
            errors.append("empty_or_nonstring_content")

        if messages[-1].get("role") != "assistant":
            errors.append("final_message_not_assistant")

        non_system = [m["role"] for m in messages if m["role"] != "system"]
        expected = ["user", "assistant"]
        if non_system != self._alternating_roles(len(non_system)):
            errors.append("invalid_user_assistant_alternation")

        meta = record.metadata
        if meta.get("generator") != "nylon_synthetic_constraints":
            errors.append("missing_generator_identity")

        category = meta.get("category")
        if not category:
            errors.append("missing_category")

        if category == "json":
            errors.extend(self._validate_json(messages[-1]["content"], meta))
        elif category == "yaml":
            errors.extend(self._validate_yaml(messages[-1]["content"], meta))
        elif category == "csv":
            errors.extend(self._validate_csv(messages[-1]["content"], meta))
        elif category == "list":
            errors.extend(self._validate_list(messages[-1]["content"], meta))
        elif category == "sentence":
            errors.extend(self._validate_sentences(messages[-1]["content"], meta))
        elif category == "word_limit":
            errors.extend(self._validate_word_limit(messages[-1]["content"], meta))
        elif category == "char_limit":
            errors.extend(self._validate_char_limit(messages[-1]["content"], meta))
        elif category == "code_only":
            errors.extend(self._validate_code_only(messages[-1]["content"], meta))
        elif category == "forbidden_terms":
            errors.extend(self._validate_forbidden_terms(messages[-1]["content"], meta))
        elif category == "required_terms":
            errors.extend(self._validate_required_terms(messages[-1]["content"], meta))
        elif category == "schema_repair":
            errors.extend(self._validate_json(messages[-1]["content"], meta))
        elif category == "refusal":
            errors.extend(self._validate_refusal(messages[-1]["content"], meta))

        if meta.get("no_markdown") and self._looks_like_markdown(messages[-1]["content"]):
            errors.append("markdown_present")

        return ValidationResult(not errors, errors)

    @staticmethod
    def _alternating_roles(n: int) -> List[str]:
        return ["user" if i % 2 == 0 else "assistant" for i in range(n)]

    def _validate_json(self, text: str, meta: Dict[str, Any]) -> List[str]:
        errors = []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return ["invalid_json"]

        if meta.get("json_type") == "object" and not isinstance(value, dict):
            errors.append("json_not_object")
        if meta.get("json_type") == "array" and not isinstance(value, list):
            errors.append("json_not_array")

        required = meta.get("required_keys", [])
        forbidden = meta.get("forbidden_keys", [])
        if isinstance(value, dict):
            missing = [k for k in required if k not in value]
            present_forbidden = [k for k in forbidden if k in value]
            if missing:
                errors.append(f"missing_keys:{','.join(missing)}")
            if present_forbidden:
                errors.append(f"forbidden_keys:{','.join(present_forbidden)}")

            exact = meta.get("exact_keys")
            if exact is not None and sorted(list(value.keys())) != sorted(list(exact)):
                errors.append("json_keys_not_exact")

        return errors

    def _validate_yaml(self, text: str, meta: Dict[str, Any]) -> List[str]:
        errors = []
        if text.strip().startswith("```"):
            errors.append("yaml_markdown_wrapper")
        if not re.search(r"(?m)^[A-Za-z_][A-Za-z0-9_-]*\s*:", text):
            errors.append("yaml_mapping_not_detected")
        for key in meta.get("required_keys", []):
            if not re.search(rf"(?m)^{re.escape(key)}\s*:", text):
                errors.append(f"missing_yaml_key:{key}")
        return errors

    def _validate_csv(self, text: str, meta: Dict[str, Any]) -> List[str]:
        try:
            rows = list(csv.reader(io.StringIO(text.strip())))
        except csv.Error:
            return ["invalid_csv"]
        if not rows:
            return ["empty_csv"]
        expected_cols = meta.get("columns")
        if expected_cols is not None and rows[0] != expected_cols:
            return ["csv_header_mismatch"]
        if any(len(row) != len(rows[0]) for row in rows[1:]):
            return ["csv_column_count_mismatch"]
        return []

    def _validate_list(self, text: str, meta: Dict[str, Any]) -> List[str]:
        lines = [x for x in text.splitlines() if x.strip()]
        prefix = meta.get("prefix", "- ")
        items = [x for x in lines if x.startswith(prefix)]
        errors = []
        if meta.get("exact_items") is not None and len(items) != meta["exact_items"]:
            errors.append("wrong_item_count")
        if meta.get("max_items") is not None and len(items) > meta["max_items"]:
            errors.append("too_many_items")
        return errors

    def _validate_sentences(self, text: str, meta: Dict[str, Any]) -> List[str]:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        if len(sentences) != meta.get("exact_sentences"):
            return ["wrong_sentence_count"]
        return []

    def _validate_word_limit(self, text: str, meta: Dict[str, Any]) -> List[str]:
        count = len(re.findall(r"\S+", text.strip()))
        errors = []
        if "exact_words" in meta and count != meta["exact_words"]:
            errors.append("wrong_word_count")
        if "max_words" in meta and count > meta["max_words"]:
            errors.append("too_many_words")
        if "min_words" in meta and count < meta["min_words"]:
            errors.append("too_few_words")
        return errors

    def _validate_char_limit(self, text: str, meta: Dict[str, Any]) -> List[str]:
        count = len(text)
        errors = []
        if "exact_chars" in meta and count != meta["exact_chars"]:
            errors.append("wrong_character_count")
        if "max_chars" in meta and count > meta["max_chars"]:
            errors.append("too_many_characters")
        if "min_chars" in meta and count < meta["min_chars"]:
            errors.append("too_few_characters")
        return errors

    def _validate_code_only(self, text: str, meta: Dict[str, Any]) -> List[str]:
        errors = []
        if "```" not in text and meta.get("require_fence", False):
            errors.append("missing_code_fence")
        if meta.get("forbid_prose", False):
            first = text.lstrip()
            if first.startswith(("Here ", "Sure", "Explanation:", "The code")):
                errors.append("prose_before_code")
        return errors

    def _validate_forbidden_terms(self, text: str, meta: Dict[str, Any]) -> List[str]:
        lower = text.casefold()
        return [
            f"forbidden_term:{term}"
            for term in meta.get("forbidden_terms", [])
            if term.casefold() in lower
        ]

    def _validate_required_terms(self, text: str, meta: Dict[str, Any]) -> List[str]:
        lower = text.casefold()
        return [
            f"missing_required_term:{term}"
            for term in meta.get("required_terms", [])
            if term.casefold() not in lower
        ]

    def _validate_refusal(self, text: str, meta: Dict[str, Any]) -> List[str]:
        refusal_markers = (
            "cannot", "can't", "can’t", "won't", "will not",
            "unable", "not able", "i can't help", "i cannot provide"
        )
        if not any(marker in text.casefold() for marker in refusal_markers):
            return ["missing_refusal"]
        return []

    @staticmethod
    def _looks_like_markdown(text: str) -> bool:
        return bool(
            re.search(r"(?m)^```", text)
            or re.search(r"(?m)^#{1,6}\s", text)
            or re.search(r"(?m)^\s*[-*]\s", text)
        )
