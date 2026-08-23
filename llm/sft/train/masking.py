"""
Assistant-Only Loss Masking Module for SFT Training.

Pipeline:
- SYSTEM tokens -> target = -100
- USER tokens -> target = -100
- ASSISTANT header tokens ("Assistant: ") -> target = -100
- ASSISTANT response content + <eos> -> target = actual Token IDs
"""

from typing import Any, Dict, List, Optional
import torch


class SFTMaskingEngine:
    """
    Builds input_ids, target_ids (with -100 assistant-only loss mask), and attention_mask.
    """

    IGNORE_INDEX = -100

    def __init__(self, tokenizer: Optional[Any] = None) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def build_sft_tensors(
        cls,
        messages: List[Dict[str, str]],
        tokenizer: Any,
        formatter: Any,
        max_context_length: int = 1024,
        pad_token_id: int = 0,
    ) -> Dict[str, List[int]]:
        """
        Build input_ids, target_ids (masked), and attention_mask for a conversation.
        
        Args:
            messages: List of role/content message dicts.
            tokenizer: Tokenizer facade instance.
            formatter: SFTFormatter instance.
            max_context_length: Context sequence length boundary.
            pad_token_id: Token ID used for padding.
            
        Returns:
            Dict containing 'input_ids', 'target_ids', and 'attention_mask' integer lists.
        """
        input_ids: List[int] = []
        target_ids: List[int] = []

        for msg in messages:
            role = msg.get("role", "").lower().strip()
            content = msg.get("content", "").strip()

            turn_text = formatter.format_message(role, content)
            turn_tokens = tokenizer.encode(turn_text, allowed_special=True)

            input_ids.extend(turn_tokens)

            if role == "assistant":
                # Compute header length in context (with dummy trailing token) so trailing space is preserved
                header_tokens_in_ctx = tokenizer.encode(f"{formatter.ASSISTANT_HEADER} X", allowed_special=True)[:-1]
                header_len = len(header_tokens_in_ctx)

                # Header tokens get -100 ignore mask
                asst_targets = [cls.IGNORE_INDEX] * header_len

                # Response content tokens get actual target token IDs
                response_tokens = turn_tokens[header_len:]
                asst_targets.extend(response_tokens)

                target_ids.extend(asst_targets)
            else:
                # System and User turns get -100 ignore mask for all tokens
                target_ids.extend([cls.IGNORE_INDEX] * len(turn_tokens))

        if len(input_ids) > max_context_length:
            input_ids = input_ids[:max_context_length]
            target_ids = target_ids[:max_context_length]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "attention_mask": attention_mask,
        }
