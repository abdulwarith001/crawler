"""
SFT Quality Engine & Structural Validation.

Computes fast structural metrics, evaluates repetition, validates code fences,
applies conservative fluff stripping, and calculates deterministic quality scores.
"""

from typing import Optional, Tuple
from llm.sft.data.config import QualityConfig, NormalizeConfig
from llm.sft.data.models import SFTSample, SFTMessage, SFTStructuralMetrics
from llm.sft.data.validation.code_fence import CodeFenceValidator
from llm.sft.data.quality.fluff_filter import FluffFilter
from llm.sft.data.quality.identity_filter import IdentityFilter


class QualityEngine:
    """
    Evaluates and validates SFTSample quality and structural integrity.
    """

    def __init__(self, config: QualityConfig, normalize_config: Optional[NormalizeConfig] = None) -> None:
        self.config = config
        self.normalize_config = normalize_config or NormalizeConfig()

    @staticmethod
    def compute_repetition_ratio(text: str, n: int = 4) -> float:
        """Compute n-gram repetition ratio over character tokens."""
        clean = "".join(c.lower() for c in text if c.isalnum() or c.isspace())
        words = clean.split()
        if len(words) < n:
            return 0.0
        ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
        unique_ngrams = set(ngrams)
        return 1.0 - (len(unique_ngrams) / len(ngrams))

    def evaluate_sample(self, sample: SFTSample) -> Tuple[bool, Optional[str]]:
        """
        Run validation, transformations, and quality scoring on an SFTSample.
        
        Returns:
            (is_accepted, rejection_reason)
        """
        # 1. Structural message sequence validation
        if not sample.messages or len(sample.messages) < 2:
            return False, "insufficient_turns"

        has_user = any(m.role == "user" for m in sample.messages)
        has_asst = any(m.role == "assistant" for m in sample.messages)
        if not has_user or not has_asst:
            return False, "missing_user_or_assistant_role"

        # Check turn alternation (cannot have two consecutive assistant turns)
        last_role = None
        for m in sample.messages:
            if m.role == last_role and m.role in ("user", "assistant"):
                return False, f"consecutive_turns_of_role_{m.role}"
            last_role = m.role

        # 2. Process each turn & apply code fence validation + fluff filter
        cleaned_messages = []
        for m in sample.messages:
            content = m.content.strip()

            if m.role == "assistant":
                # Check / repair code fences
                if self.config.enforce_closed_code_fences:
                    is_fence_valid, repaired_content, was_repaired = CodeFenceValidator.validate_and_repair(content)
                    if not is_fence_valid:
                        return False, "malformed_code_fences"
                    if was_repaired:
                        content = repaired_content
                        sample.provenance.record_transformation("repaired_code_fence")

                # Strip fluff / normalize boilerplate
                if self.normalize_config.remove_redundant_boilerplate:
                    fluff_cleaned, was_fluff_stripped = FluffFilter.clean_response(content, config=self.normalize_config)
                    if was_fluff_stripped:
                        content = fluff_cleaned
                        sample.provenance.record_transformation("stripped_boilerplate")

                # Reject 3rd-party model/company identity leakage
                is_clean_identity, identity_reason = IdentityFilter.check_text(content)
                if not is_clean_identity:
                    return False, identity_reason

            if not content:
                return False, f"empty_turn_content_for_{m.role}"

            cleaned_messages.append(SFTMessage(role=m.role, content=content))

        sample.messages = cleaned_messages

        # 3. Compute structural metrics
        prompt_chars = sum(len(m.content) for m in sample.messages if m.role in ("system", "user"))
        response_chars = sum(len(m.content) for m in sample.messages if m.role == "assistant")
        total_chars = prompt_chars + response_chars
        code_fence_count = sum(m.content.count("```") for m in sample.messages)
        has_code = code_fence_count >= 2 or any("def " in m.content or "function " in m.content for m in sample.messages)
        
        full_text = " ".join(m.content for m in sample.messages)
        rep_ratio = self.compute_repetition_ratio(full_text)

        metrics = SFTStructuralMetrics(
            prompt_char_len=prompt_chars,
            response_char_len=response_chars,
            total_char_len=total_chars,
            turn_count=len(sample.messages),
            code_fence_count=code_fence_count,
            has_code=has_code,
            repetition_ratio=rep_ratio,
        )
        sample.metrics = metrics

        # 4. Enforce quality & length thresholds
        if prompt_chars < self.config.min_prompt_chars:
            return False, f"prompt_too_short_{prompt_chars}"
        if prompt_chars > self.config.max_prompt_chars:
            return False, f"prompt_too_long_{prompt_chars}"
        if response_chars < self.config.min_response_chars:
            return False, f"response_too_short_{response_chars}"
        if response_chars > self.config.max_response_chars:
            return False, f"response_too_long_{response_chars}"
        if total_chars > self.config.max_total_chars:
            return False, f"total_chars_exceeded_{total_chars}"
        if rep_ratio > self.config.max_repetition_ratio:
            return False, f"excessive_repetition_{rep_ratio:.2f}"

        # 5. Deterministic Quality Score calculation [0.0 - 1.0]
        # Formula: Base 1.0 minus repetition penalty, boosted by code structure and reasonable length
        score = 1.0
        score -= rep_ratio * 0.5
        if has_code and code_fence_count >= 2:
            score += 0.1  # Code structure bonus
        if metrics.turn_count >= 4:
            score += 0.05  # Rich multi-turn bonus
        if response_chars < 50:
            score -= 0.2  # Penalty for very short responses

        score = max(0.0, min(1.0, score))
        sample.quality_score = score

        if score < self.config.min_quality_score:
            return False, f"low_quality_score_{score:.2f}"

        return True, None
