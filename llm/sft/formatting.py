"""Backward-compatibility forwarding to llm.sft.train.formatting."""

from llm.sft.train.formatting import (
    SFTFormatter,
    SYSTEM_HEADER,
    USER_HEADER,
    ASSISTANT_HEADER,
    EOS_TOKEN,
)

__all__ = [
    "SFTFormatter",
    "SYSTEM_HEADER",
    "USER_HEADER",
    "ASSISTANT_HEADER",
    "EOS_TOKEN",
]
