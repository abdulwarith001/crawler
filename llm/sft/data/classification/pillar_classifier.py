"""
SFT Capability and Pillar Classification Module.
"""

from typing import List
from llm.sft.data.models import SFTSample, PillarType


class PillarClassifier:
    """
    Validates and enriches sample capability tags and mixture pillars.
    """

    VALID_PILLARS: set = {"code", "reasoning", "conversation", "constraints", "tools"}

    @classmethod
    def classify_and_tag(cls, sample: SFTSample) -> None:
        """
        Ensure pillar is valid and derive capability tags from message content.
        """
        if sample.pillar not in cls.VALID_PILLARS:
            sample.pillar = "conversation"

        full_text = " ".join(m.content.lower() for m in sample.messages)
        capabilities = list(sample.capabilities)

        if "```" in full_text or "def " in full_text or "class " in full_text or "function" in full_text:
            if "code_generation" not in capabilities:
                capabilities.append("code_generation")

        if any(w in full_text for w in ("step-by-step", "therefore", "let's calculate", "derive", "proof", "step 1:")):
            if "chain_of_thought" not in capabilities:
                capabilities.append("chain_of_thought")

        if any(w in full_text for w in ("json", "yaml", "xml", "markdown table", "schema")):
            if "format_following" not in capabilities:
                capabilities.append("format_following")

        if len(sample.messages) >= 4:
            if "multi_turn_dialogue" not in capabilities:
                capabilities.append("multi_turn_dialogue")

        sample.capabilities = capabilities
