"""
Conservative Boilerplate & Redundancy Normalizer.

Preserves natural conversational transitions (e.g., 'Sure, here is...', 'Let's work through this...')
while stripping meaningless robotic disclaimers and repetitive closing boilerplate.
"""

import re
from typing import Tuple
from llm.sft.data.config import NormalizeConfig


class FluffFilter:
    """
    Conservative normalizer for conversational text.
    Ensures natural phrasing is preserved while eliminating repetitive AI disclaimers.
    """

    # Only strip purely robotic/disclaimer intros, NEVER natural conversational openers
    ROBOTIC_DISCLAIMER_PATTERNS = [
        re.compile(r"^(?:as\s+an\s+ai\s+language\s+model|as\s+an\s+ai)[,\s]+", re.IGNORECASE),
        re.compile(r"^(?:i\s+am\s+an\s+ai\s+designed\s+to\s+assist\s+you)[,\s\.]+", re.IGNORECASE),
    ]

    # Outro disclaimer patterns that add no semantic value
    REDUNDANT_OUTRO_PATTERNS = [
        re.compile(r"\s*(?:i\s+hope\s+this\s+helps[!.]*|let\s+me\s+know\s+if\s+you\s+have\s+(?:any\s+|other\s+)?questions[!.]*)\s*$", re.IGNORECASE),
        re.compile(r"\s*feel\s+free\s+to\s+ask\s+if\s+you\s+need\s+further\s+assistance[!.]*\s*$", re.IGNORECASE),
    ]

    @classmethod
    def clean_response(
        cls,
        text: str,
        config: NormalizeConfig = NormalizeConfig(),
    ) -> Tuple[str, bool]:
        """
        Conservatively normalize response boilerplate.
        
        Returns:
            (cleaned_text, was_modified)
        """
        if not config.remove_redundant_boilerplate:
            return text, False

        original = text
        cleaned = text.strip()

        # Do not modify if text starts with code block
        if cleaned.startswith("```"):
            return original, False

        # Only strip purely robotic disclaimers
        for pattern in cls.ROBOTIC_DISCLAIMER_PATTERNS:
            match = pattern.match(cleaned)
            if match:
                cleaned = cleaned[match.end():].lstrip()
                break

        # Strip redundant outro boilerplate (iteratively)
        while True:
            changed = False
            for pattern in cls.REDUNDANT_OUTRO_PATTERNS:
                match = pattern.search(cleaned)
                if match:
                    cleaned = cleaned[:match.start()].rstrip()
                    changed = True
            if not changed:
                break

        # If cleanup emptied the response, restore original
        if not cleaned:
            return original, False

        was_modified = (cleaned != original.strip())
        return cleaned, was_modified
