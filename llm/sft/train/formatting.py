"""
SFT Conversation Formatting Module.

Provides deterministic chat formatting compatible with the Stage 1 vocabulary.
Does NOT invent non-existent ChatML special tokens (<|im_start|>, <|im_end|>).
Uses clean role headers (System:, User:, Assistant:) with <eos> turn boundaries.
"""

from typing import Any, Dict, List, Optional, Tuple

SYSTEM_HEADER = "System:"
USER_HEADER = "User:"
ASSISTANT_HEADER = "Assistant:"
TOOL_HEADER = "Tool:"
EOS_TOKEN = "<eos>"


class SFTFormatter:
    """
    Deterministic conversation formatter for SFT training and inference.
    """

    SYSTEM_HEADER = SYSTEM_HEADER
    USER_HEADER = USER_HEADER
    ASSISTANT_HEADER = ASSISTANT_HEADER
    TOOL_HEADER = TOOL_HEADER
    EOS_TOKEN = EOS_TOKEN

    def __init__(self, tokenizer: Optional[Any] = None) -> None:
        self.tokenizer = tokenizer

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
        elif clean_role == "tool":
            return f"{TOOL_HEADER} {clean_content}\n\n"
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
    def format_dialogue(cls, messages: List[Dict[str, str]]) -> str:
        """Alias for format_conversation."""
        return cls.format_conversation(messages)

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
            elif role == "tool":
                formatted_parts.append(f"{TOOL_HEADER} {content}\n\n")

        # Append trailing Assistant header for continuation
        formatted_parts.append(f"{ASSISTANT_HEADER} ")
        return "".join(formatted_parts)

    @classmethod
    def format_reasoning_message(cls, thought: str, answer: str) -> str:
        """
        Format a Long-CoT reasoning response turn with <think>...</think> delimiters.
        
        Args:
            thought: Deliberate reasoning chain / scratchpad text.
            answer: Final code or answer text.
            
        Returns:
            Formatted reasoning turn string.
        """
        clean_thought = thought.strip()
        clean_answer = answer.strip()
        content = f"<think>\n{clean_thought}\n</think>\n\n{clean_answer}"
        return cls.format_message("assistant", content)

    @staticmethod
    def parse_reasoning_response(response: str) -> Tuple[str, str]:
        """
        Parse a model completion into (thought_chain, final_answer).
        
        Args:
            response: Full raw assistant response text.
            
        Returns:
            Tuple of (thought_str, final_answer_str).
        """
        import re
        # Match <think>...</think>
        think_pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
        match = think_pattern.search(response)
        if match:
            thought = match.group(1).strip()
            answer = think_pattern.sub("", response).strip()
            return thought, answer
        return "", response.strip()

    @staticmethod
    def extract_code_blocks(text: str, language: str = "python") -> List[str]:
        """
        Extract code blocks from markdown text.
        
        Args:
            text: Input text containing markdown code fences.
            language: Target programming language filter.
            
        Returns:
            List of extracted code strings.
        """
        import re
        pattern = re.compile(rf"```{language}\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
        matches = pattern.findall(text)
        if not matches:
            # Fallback to generic ``` code fences
            generic_pattern = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)
            matches = generic_pattern.findall(text)
        return [m.strip() for m in matches if m.strip()]

    @classmethod
    def encode_inference_prompt(cls, messages: List[Dict[str, str]], tokenizer: Any) -> List[int]:
        """
        Encode an inference conversation into token IDs ensuring the prompt token boundary
        matches the exact training sequence prefix through the space token after Assistant:.
        """
        prompt_text = cls.format_inference_prompt(messages)
        prompt_ids = tokenizer.encode(prompt_text, allowed_special=True)

        space_token_id = tokenizer.encode(" ", allowed_special=True)[0]
        if prompt_ids and prompt_ids[-1] != space_token_id:
            prompt_ids.append(space_token_id)

        return prompt_ids
