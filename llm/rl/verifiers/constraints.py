"""
Instruction & Formatting Constraint Verifier for Stage 4 Reinforcement Learning.

Validates:
1. Negative constraints (forbidden phrases or keywords).
2. Length constraints (min/max words, characters, exact bullet points).
3. Structural formatting (strict JSON, Markdown tables, XML tag encapsulation).
4. Required phrases.
5. Thought-isolation (evaluates constraints on user-facing solution, not internal <think> deliberation).
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .base import Verifier, VerificationResult
from ..problems.base import Problem
from ..trajectory.budget_controller import BudgetController, BudgetConfig


@dataclass
class ConstraintCheckResult:
    name: str
    passed: bool
    penalty: float
    message: str


class ConstraintVerifier(Verifier):
    """
    Deterministic verifier for instruction following and format constraints.
    """

    def __init__(
        self,
        thought_stripping: bool = True,
        default_penalty: float = -0.2,
    ) -> None:
        self.thought_stripping = thought_stripping
        self.default_penalty = default_penalty
        self.budget_controller = BudgetController(BudgetConfig(strip_thoughts_for_user=True))

    def _extract_eval_text(self, response: str) -> str:
        """Strips <think>...</think> blocks if present so constraints apply to the visible solution."""
        if not self.thought_stripping:
            return response
        res = self.budget_controller.process_completion(response)
        return res.clean_solution

    def verify(self, problem: Problem, response: str) -> VerificationResult:
        """
        Evaluates completion against configured constraints in problem.verifier_config.
        """
        cfg = problem.verifier_config or {}
        eval_text = self._extract_eval_text(response).strip()

        checks: List[ConstraintCheckResult] = []

        # 1. Negative Constraints (Phrases that MUST NOT appear)
        forbidden_phrases = cfg.get("negative_constraints") or cfg.get("forbidden_phrases", [])
        lower_text = eval_text.lower()
        for phrase in forbidden_phrases:
            p_clean = phrase.strip().lower()
            if p_clean and p_clean in lower_text:
                checks.append(
                    ConstraintCheckResult(
                        name=f"forbidden_phrase:{phrase}",
                        passed=False,
                        penalty=0.4,
                        message=f"Violated negative constraint: response contained forbidden phrase '{phrase}'.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name=f"forbidden_phrase:{phrase}",
                        passed=True,
                        penalty=0.0,
                        message=f"Respected negative constraint: '{phrase}' absent.",
                    )
                )

        # 2. Required Phrases
        required_phrases = cfg.get("required_phrases", [])
        for phrase in required_phrases:
            p_clean = phrase.strip().lower()
            if p_clean and p_clean not in lower_text:
                checks.append(
                    ConstraintCheckResult(
                        name=f"required_phrase:{phrase}",
                        passed=False,
                        penalty=0.3,
                        message=f"Missing required phrase: '{phrase}'.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name=f"required_phrase:{phrase}",
                        passed=True,
                        penalty=0.0,
                        message=f"Included required phrase: '{phrase}'.",
                    )
                )

        # 3. Word Count Bounds
        words = eval_text.split()
        word_count = len(words)

        min_words = cfg.get("min_words")
        if min_words is not None and word_count < min_words:
            checks.append(
                ConstraintCheckResult(
                    name="min_words",
                    passed=False,
                    penalty=0.3,
                    message=f"Length too short: got {word_count} words, required at least {min_words}.",
                )
            )
        elif min_words is not None:
            checks.append(
                ConstraintCheckResult(
                    name="min_words",
                    passed=True,
                    penalty=0.0,
                    message=f"Met minimum word count ({word_count} >= {min_words}).",
                )
            )

        max_words = cfg.get("max_words")
        if max_words is not None and word_count > max_words:
            checks.append(
                ConstraintCheckResult(
                    name="max_words",
                    passed=False,
                    penalty=0.3,
                    message=f"Length too long: got {word_count} words, maximum allowed is {max_words}.",
                )
            )
        elif max_words is not None:
            checks.append(
                ConstraintCheckResult(
                    name="max_words",
                    passed=True,
                    penalty=0.0,
                    message=f"Met maximum word count ({word_count} <= {max_words}).",
                )
            )

        # 4. Bullet Point Count
        exact_bullets = cfg.get("exact_bullet_points")
        if exact_bullets is not None:
            # Count lines starting with -, *, or number followed by period
            bullet_lines = [
                line for line in eval_text.splitlines()
                if re.match(r"^\s*([*\-+]|\d+\.)\s+", line)
            ]
            actual_bullets = len(bullet_lines)
            if actual_bullets != exact_bullets:
                checks.append(
                    ConstraintCheckResult(
                        name="exact_bullet_points",
                        passed=False,
                        penalty=0.4,
                        message=f"Bullet count mismatch: got {actual_bullets} bullet points, required exactly {exact_bullets}.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name="exact_bullet_points",
                        passed=True,
                        penalty=0.0,
                        message=f"Correct bullet point count ({actual_bullets}).",
                    )
                )

        # 5. Format Constraints
        format_req = (cfg.get("format") or "").lower().strip()
        if format_req == "json":
            # Test JSON validity
            cleaned_json = eval_text
            # Extract from markdown json codeblock if present
            json_block = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", eval_text, re.DOTALL)
            if json_block:
                cleaned_json = json_block.group(1).strip()
            elif eval_text.startswith("```") and eval_text.endswith("```"):
                cleaned_json = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", eval_text).strip()

            try:
                json.loads(cleaned_json)
                checks.append(
                    ConstraintCheckResult(
                        name="format:json",
                        passed=True,
                        penalty=0.0,
                        message="Response is valid JSON.",
                    )
                )
            except Exception as err:
                checks.append(
                    ConstraintCheckResult(
                        name="format:json",
                        passed=False,
                        penalty=0.5,
                        message=f"Invalid JSON format: {err}",
                    )
                )

        elif format_req == "markdown_table":
            has_table = False
            lines = [l.strip() for l in eval_text.splitlines() if l.strip()]
            for i in range(len(lines) - 1):
                if lines[i].startswith("|") and lines[i].endswith("|"):
                    # Check next line for divider
                    if re.match(r"^\|(\s*:?-+:?\s*\|)+$", lines[i + 1]):
                        has_table = True
                        break
            if has_table:
                checks.append(
                    ConstraintCheckResult(
                        name="format:markdown_table",
                        passed=True,
                        penalty=0.0,
                        message="Valid markdown table structure detected.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name="format:markdown_table",
                        passed=False,
                        penalty=0.4,
                        message="Failed to format as markdown table with header divider.",
                    )
                )

        # 6. XML Tag Encapsulation
        xml_tag = cfg.get("xml_tag")
        if xml_tag:
            tag_pattern = rf"<{xml_tag}>(.*?)</{xml_tag}>"
            match = re.search(tag_pattern, eval_text, re.DOTALL)
            if match and match.group(1).strip():
                checks.append(
                    ConstraintCheckResult(
                        name=f"xml_tag:{xml_tag}",
                        passed=True,
                        penalty=0.0,
                        message=f"Found valid <{xml_tag}>...</{xml_tag}> encapsulation.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name=f"xml_tag:{xml_tag}",
                        passed=False,
                        penalty=0.4,
                        message=f"Missing or empty <{xml_tag}>...</{xml_tag}> tags.",
                    )
                )

        # 7. Casing Constraints
        casing = (cfg.get("casing") or "").lower().strip()
        if casing == "lowercase":
            letters = [c for c in eval_text if c.isalpha()]
            all_lower = all(c.islower() for c in letters) if letters else True
            if all_lower:
                checks.append(
                    ConstraintCheckResult(
                        name="casing:lowercase",
                        passed=True,
                        penalty=0.0,
                        message="Response strictly contains lowercase letters.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name="casing:lowercase",
                        passed=False,
                        penalty=0.4,
                        message="Response contains uppercase letters, violating lowercase constraint.",
                    )
                )
        elif casing == "uppercase":
            letters = [c for c in eval_text if c.isalpha()]
            all_upper = all(c.isupper() for c in letters) if letters else True
            if all_upper:
                checks.append(
                    ConstraintCheckResult(
                        name="casing:uppercase",
                        passed=True,
                        penalty=0.0,
                        message="Response strictly contains uppercase letters.",
                    )
                )
            else:
                checks.append(
                    ConstraintCheckResult(
                        name="casing:uppercase",
                        passed=False,
                        penalty=0.4,
                        message="Response contains lowercase letters, violating uppercase constraint.",
                    )
                )

        # Aggregation
        if not checks:
            return VerificationResult(
                passed=True,
                reward=1.0,
                feedback="No active constraints specified.",
                test_results={"status": "SUCCESS", "checks": []},
            )

        failed_checks = [c for c in checks if not c.passed]
        passed_all = len(failed_checks) == 0

        if passed_all:
            return VerificationResult(
                passed=True,
                reward=1.0,
                feedback=f"All {len(checks)} constraint(s) satisfied successfully.",
                test_results={"status": "SUCCESS", "checks": [c.name for c in checks]},
            )

        # Compute proportionate reward with penalty floor at 0.0
        total_penalties = sum(c.penalty for c in failed_checks)
        reward = max(0.0, 1.0 - total_penalties)
        feedback = "; ".join(c.message for c in failed_checks)

        return VerificationResult(
            passed=False,
            reward=round(reward, 3),
            feedback=feedback,
            test_results={
                "status": "CONSTRAINT_VIOLATION",
                "failed_checks": [c.name for c in failed_checks],
                "details": [c.message for c in failed_checks],
            },
        )
