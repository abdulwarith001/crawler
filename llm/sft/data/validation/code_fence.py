"""
Markdown Code Fence Validator & Deterministic Repair Module.

Ensures markdown triple-backtick (```) blocks are properly opened, closed, and formatted.
"""

import re
from typing import Tuple


class CodeFenceValidator:
    """
    Validates and repairs markdown code fences in assistant responses.
    """

    CODE_FENCE_REGEX = re.compile(r"^```(\w+)?", re.MULTILINE)

    @classmethod
    def validate_and_repair(cls, text: str) -> Tuple[bool, str, bool]:
        """
        Validate markdown code fence integrity and deterministically repair if unambiguous.
        
        Returns:
            (is_valid, repaired_text, was_repaired)
        """
        if "```" not in text:
            return True, text, False

        lines = text.split("\n")
        fence_stack = []
        
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("```"):
                tag = stripped[3:].strip()
                if not fence_stack:
                    # Opening fence
                    fence_stack.append((idx, tag))
                else:
                    # Closing fence
                    fence_stack.pop()

        # If perfectly balanced
        if not fence_stack:
            return True, text, False

        # If exactly 1 unclosed fence at the tail (common in truncated LLM outputs)
        if len(fence_stack) == 1:
            open_idx, tag = fence_stack[0]
            # Ensure there is actual code content after opening fence
            if open_idx < len(lines) - 1:
                repaired = text.rstrip() + "\n```"
                return True, repaired, True

        # Ambiguous multiple unbalanced fences -> reject
        return False, text, False
