"""
SFT Data Quality Pipeline & Validation Module.
"""

from typing import Any, Dict, List, Optional, Tuple


class QualityStats:
    """
    Tracks statistics across the quality and validation pipeline.
    """

    def __init__(self) -> None:
        self.samples_seen = 0
        self.samples_accepted = 0
        self.samples_rejected = 0
        self.rejection_reasons: Dict[str, int] = {}
        self.total_tokens = 0
        self.assistant_tokens = 0
        self.samples_hitting_limit = 0
        self.source_distribution: Dict[str, int] = {}

    def log_rejection(self, reason: str, source: str = "unknown") -> None:
        self.samples_seen += 1
        self.samples_rejected += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        self.source_distribution[source] = self.source_distribution.get(source, 0)

    def log_acceptance(
        self,
        token_count: int,
        assistant_token_count: int,
        hit_limit: bool,
        source: str = "unknown",
    ) -> None:
        self.samples_seen += 1
        self.samples_accepted += 1
        self.total_tokens += token_count
        self.assistant_tokens += assistant_token_count
        if hit_limit:
            self.samples_hitting_limit += 1
        self.source_distribution[source] = self.source_distribution.get(source, 0) + 1

    def to_dict(self) -> Dict[str, Any]:
        avg_len = self.total_tokens / max(1, self.samples_accepted)
        avg_asst_len = self.assistant_tokens / max(1, self.samples_accepted)
        limit_pct = (self.samples_hitting_limit / max(1, self.samples_accepted)) * 100.0

        return {
            "samples_seen": self.samples_seen,
            "samples_accepted": self.samples_accepted,
            "samples_rejected": self.samples_rejected,
            "rejection_reasons": self.rejection_reasons,
            "total_tokens": self.total_tokens,
            "assistant_tokens": self.assistant_tokens,
            "average_conversation_length": round(avg_len, 2),
            "average_assistant_response_length": round(avg_asst_len, 2),
            "percentage_hitting_context_limit": round(limit_pct, 2),
            "source_distribution": self.source_distribution,
        }


class SFTQualityFilter:
    """
    Validates conversation roles, order, content quality, and turn-preserving context length limit.
    """

    def __init__(self, min_assistant_length: int = 3) -> None:
        self.min_assistant_length = min_assistant_length

    def validate_conversation(self, messages: List[Dict[str, str]]) -> Tuple[bool, Optional[str]]:
        if not messages or not isinstance(messages, list):
            return False, "empty_conversation"

        # Must end with assistant
        last_role = messages[-1].get("role", "").lower().strip()
        if last_role != "assistant":
            return False, "does_not_end_with_assistant"

        has_user = False
        has_assistant = False
        expected_role = None

        for idx, msg in enumerate(messages):
            role = msg.get("role", "").lower().strip()
            content = msg.get("content", "").strip()

            if not content:
                return False, "empty_message_content"

            if role == "system":
                # System prompt must be at index 0
                if idx != 0:
                    return False, "misplaced_system_message"
            elif role == "user":
                has_user = True
                if expected_role and expected_role != "user":
                    return False, "invalid_role_ordering"
                expected_role = "assistant"
            elif role == "assistant":
                has_assistant = True
                if len(content) < self.min_assistant_length:
                    return False, "assistant_response_too_short"
                if expected_role and expected_role != "assistant":
                    return False, "invalid_role_ordering"
                expected_role = "user"
            else:
                return False, f"invalid_role_{role}"

        if not has_user:
            return False, "missing_user_message"
        if not has_assistant:
            return False, "missing_assistant_message"

        return True, None

    @staticmethod
    def truncate_preserving_turns(
        messages: List[Dict[str, str]],
        tokenizer: Any,
        formatter: Any,
        max_context_length: int = 1024,
    ) -> Tuple[List[Dict[str, str]], int, int, bool]:
        """
        Keep complete turns until adding the next turn pair would exceed max_context_length.
        Never cut an assistant response in half.
        
        Returns:
            Tuple of (truncated_messages, total_token_count, assistant_token_count, hit_limit)
        """
        # If whole conversation fits, return as-is
        formatted_full = formatter.format_conversation(messages)
        full_tokens = tokenizer.encode(formatted_full, allowed_special=True)

        if len(full_tokens) <= max_context_length:
            asst_tokens = 0
            for msg in messages:
                if msg["role"] == "assistant":
                    asst_text = msg["content"]
                    asst_tokens += len(tokenizer.encode(asst_text, allowed_special=True))
            return messages, len(full_tokens), asst_tokens, False

        # Otherwise, preserve complete turns up to the boundary
        system_msg = messages[0] if messages[0]["role"] == "system" else None
        turn_messages = messages[1:] if system_msg else messages[:]

        kept_messages = [system_msg] if system_msg else []
        hit_limit = True

        # Process user/assistant pairs
        idx = 0
        while idx < len(turn_messages):
            if idx + 1 < len(turn_messages) and turn_messages[idx]["role"] == "user" and turn_messages[idx+1]["role"] == "assistant":
                candidate = kept_messages + [turn_messages[idx], turn_messages[idx+1]]
                candidate_text = formatter.format_conversation(candidate)
                cand_tokens = tokenizer.encode(candidate_text, allowed_special=True)

                if len(cand_tokens) <= max_context_length:
                    kept_messages = candidate
                    idx += 2
                else:
                    break
            else:
                break

        # Check if we kept at least one assistant message
        if not kept_messages or kept_messages[-1]["role"] != "assistant":
            # If even the first pair exceeded context length, fallback to single pair
            return [], 0, 0, True

        final_text = formatter.format_conversation(kept_messages)
        final_token_count = len(tokenizer.encode(final_text, allowed_special=True))

        asst_tokens = 0
        for msg in kept_messages:
            if msg["role"] == "assistant":
                asst_tokens += len(tokenizer.encode(msg["content"], allowed_special=True))

        return kept_messages, final_token_count, asst_tokens, hit_limit
