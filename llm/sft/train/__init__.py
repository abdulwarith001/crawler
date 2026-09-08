"""
SFT Training Platform for Nylon V1.
"""

from .formatting import SFTFormatter, SYSTEM_HEADER, USER_HEADER, ASSISTANT_HEADER, EOS_TOKEN
from .masking import SFTMaskingEngine
from .collate import sft_collate_fn
from .dataset import SFTDataset
from .packing import PackedSFTDataset, build_document_causal_mask

__all__ = [
    "SFTFormatter",
    "SYSTEM_HEADER",
    "USER_HEADER",
    "ASSISTANT_HEADER",
    "EOS_TOKEN",
    "SFTMaskingEngine",
    "sft_collate_fn",
    "SFTDataset",
    "PackedSFTDataset",
    "build_document_causal_mask",
]
