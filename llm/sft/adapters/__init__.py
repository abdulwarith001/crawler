"""
SFT Dataset Adapters Package.
"""

from .base import BaseAdapter
from .ultrachat import UltraChatAdapter
from .slimorca import SlimOrcaAdapter
from .codefeedback import CodeFeedbackAdapter
from .oasst import OASSTAdapter
from .metamath import MetaMathAdapter

__all__ = [
    "BaseAdapter",
    "UltraChatAdapter",
    "SlimOrcaAdapter",
    "CodeFeedbackAdapter",
    "OASSTAdapter",
    "MetaMathAdapter",
]
