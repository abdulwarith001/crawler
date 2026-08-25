"""
DPO Preference Pair Formatting Module.
"""

from typing import Any, Dict, List, Optional
from llm.sft.train.formatting import (
    SFTFormatter,
    SYSTEM_HEADER,
    USER_HEADER,
    ASSISTANT_HEADER,
    EOS_TOKEN,
)


class DPOFormatter:
    """
    Formatter for DPO prompt-response pairs.
    """

    SYSTEM_HEADER = SYSTEM_HEADER
    USER_HEADER = USER_HEADER
    ASSISTANT_HEADER = ASSISTANT_HEADER
    EOS_TOKEN = EOS_TOKEN

    @classmethod
    def format_prompt(cls, prompt_text: str) -> str:
        """Format prompt with User header and Assistant turn prefix."""
        clean = prompt_text.strip()
        if not clean.startswith("User:") and not clean.startswith("System:"):
            return f"{cls.USER_HEADER} {clean}\n\n{cls.ASSISTANT_HEADER} "
        if not clean.endswith(f"{cls.ASSISTANT_HEADER} "):
            return f"{clean}\n\n{cls.ASSISTANT_HEADER} "
        return clean

    @classmethod
    def format_response(cls, response_text: str) -> str:
        """Format response ensuring proper <eos> termination."""
        clean = response_text.strip()
        if not clean.endswith(cls.EOS_TOKEN):
            return f"{clean}{cls.EOS_TOKEN}\n\n"
        return f"{clean}\n\n"
