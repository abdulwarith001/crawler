"""
SFT Conversation Formatting Module.

Provides deterministic chat formatting compatible with the Stage 1 vocabulary.
Does NOT invent non-existent ChatML special tokens (<|im_start|>, <|im_end|>).
Uses clean role headers (System:, User:, Assistant:) with <eos> turn boundaries.
"""

from typing import Dict, List, Optional, Tuple

SYSTEM_HEADER = "System:"
USER_HEADER = "User:"
ASSISTANT_HEADER = "Assistant:"
EOS_TOKEN = "<eos>"


class SFTFormatter:
    """
    Deterministic conversation formatter for SFT training and inference.
    """

    SYSTEM_HEADER = SYSTEM_HEADER
    USER_HEADER = USER_HEADER
    ASSISTANT_HEADER = ASSISTANT_HEADER
    EOS_TOKEN = EOS_TOKEN

    @staticmethod
    def format_message(role: str, content: str) -> str:
        """
        Format a single message turn.
        
        Args:
            role: Message role ('system', 'user', 'assistant').
            content: Message string content.
            
        Returns:
            Formatted turn string.
        """
        clean_role = role.lower().strip()
        clean_content = content.strip()

        if clean_role == "system":
            return f"{SYSTEM_HEADER} {clean_content}\n\n"
        elif clean_role == "user":
            return f"{USER_HEADER} {clean_content}\n\n"
        elif clean_role == "assistant":
            return f"{ASSISTANT_HEADER} {clean_content}{EOS_TOKEN}\n\n"
        else:
            raise ValueError(f"Unsupported message role: '{role}'")

    @classmethod
    def format_conversation(cls, messages: List[Dict[str, str]]) -> str:
        """
        Format a complete multi-turn conversation into a single string.
        
        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            
        Returns:
            Formatted full conversation text.
        """
        if not messages:
            raise ValueError("Messages list cannot be empty.")

        formatted_turns = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            formatted_turns.append(cls.format_message(role, content))

        return "".join(formatted_turns)

    @classmethod
    def format_inference_prompt(cls, messages: List[Dict[str, str]]) -> str:
        """
        Format a conversation for inference prompt generation (up to the Assistant header).
        The model will complete the assistant response.
        
        Args:
            messages: List of message dicts up to the final user turn.
            
        Returns:
            Inference prompt string ending with 'Assistant: '.
        """
        if not messages:
            raise ValueError("Messages list cannot be empty.")

        formatted_parts = []
        for msg in messages:
            role = msg.get("role", "").lower().strip()
            content = msg.get("content", "").strip()

            if role == "system":
                formatted_parts.append(f"{SYSTEM_HEADER} {content}\n\n")
            elif role == "user":
                formatted_parts.append(f"{USER_HEADER} {content}\n\n")
            elif role == "assistant":
                formatted_parts.append(f"{ASSISTANT_HEADER} {content}{EOS_TOKEN}\n\n")

        # Append trailing Assistant header for continuation
        formatted_parts.append(f"{ASSISTANT_HEADER} ")
        return "".join(formatted_parts)
