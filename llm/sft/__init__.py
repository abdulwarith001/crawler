"""
Supervised Fine-Tuning (SFT) Architecture for Nylon V1.

Subpackages:
- llm.sft.data: SFT Multi-Pillar Data Engineering Platform
- llm.sft.train: SFT Token Formatting, Dataset Encoding, Loss Masking & Collation
- llm.sft.eval: SFT Instruction & Generation Evaluation Platform
"""

from llm.sft.train.formatting import (
    SFTFormatter,
    SYSTEM_HEADER,
    USER_HEADER,
    ASSISTANT_HEADER,
    EOS_TOKEN,
)
from llm.sft.train.masking import SFTMaskingEngine
from llm.sft.train.collate import sft_collate_fn
from llm.sft.train.dataset import SFTDataset

__all__ = [
    "SFTFormatter",
    "SYSTEM_HEADER",
    "USER_HEADER",
    "ASSISTANT_HEADER",
    "EOS_TOKEN",
    "SFTMaskingEngine",
    "sft_collate_fn",
    "SFTDataset",
]
