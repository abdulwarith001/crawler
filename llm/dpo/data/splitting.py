"""
DPO Dataset Deterministic Splitting Module.
"""

import random
from typing import List, Tuple
from llm.dpo.data.models import DPOPreferencePair


class DPOSplitter:
    """Splits preference pairs into deterministic train and validation sets."""

    def __init__(self, train_ratio: float = 0.9, seed: int = 42) -> None:
        self.train_ratio = train_ratio
        self.seed = seed

    def split(self, pairs: List[DPOPreferencePair]) -> Tuple[List[DPOPreferencePair], List[DPOPreferencePair]]:
        shuffled = pairs[:]
        random.seed(self.seed)
        random.shuffle(shuffled)

        split_idx = int(len(shuffled) * self.train_ratio)
        train_set = shuffled[:split_idx]
        val_set = shuffled[split_idx:]
        return train_set, val_set
