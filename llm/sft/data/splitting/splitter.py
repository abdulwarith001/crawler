"""
Leakage-Safe Deterministic Train / Validation Splitter.

Groups samples with shared prompts or near-duplicate signatures into atomic groups
so related examples NEVER cross train/validation boundaries.
"""

from collections import defaultdict
import random
from typing import Any, Dict, List, Tuple
from llm.sft.data.models import SFTSample


class LeakageSafeSplitter:
    """
    Splits samples into Train and Validation sets deterministically without group leakage.
    """

    def __init__(self, validation_ratio: float = 0.05, seed: int = 42) -> None:
        self.val_ratio = validation_ratio
        self.seed = seed

    def split_dataset(
        self, samples: List[SFTSample]
    ) -> Tuple[List[SFTSample], List[SFTSample], Dict[str, Any]]:
        """
        Partition samples into (train_samples, val_samples, split_stats).
        """
        rng = random.Random(self.seed)

        # 1. Group samples by prompt_hash to prevent prompt leakage
        groups: Dict[str, List[SFTSample]] = defaultdict(list)
        for s in samples:
            group_key = s.prompt_hash or s.id
            groups[group_key].append(s)

        group_keys = list(groups.keys())
        # Sort keys deterministically before shuffling
        group_keys.sort()
        rng.shuffle(group_keys)

        total_samples = len(samples)
        target_val_count = max(1, int(round(total_samples * self.val_ratio)))

        train_samples: List[SFTSample] = []
        val_samples: List[SFTSample] = []
        val_count = 0

        # Allocate groups to validation until target reached
        for k in group_keys:
            group = groups[k]
            if val_count + len(group) <= target_val_count or val_count == 0:
                val_samples.extend(group)
                val_count += len(group)
            else:
                train_samples.extend(group)

        # Deterministic shuffle within splits
        rng.shuffle(train_samples)
        rng.shuffle(val_samples)

        stats = {
            "total_samples": total_samples,
            "total_groups": len(group_keys),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "actual_val_ratio": len(val_samples) / total_samples if total_samples > 0 else 0.0,
            "train_pillars": defaultdict(int),
            "val_pillars": defaultdict(int),
        }

        for s in train_samples:
            stats["train_pillars"][s.pillar] += 1
        for s in val_samples:
            stats["val_pillars"][s.pillar] += 1

        stats["train_pillars"] = dict(stats["train_pillars"])
        stats["val_pillars"] = dict(stats["val_pillars"])

        return train_samples, val_samples, stats


# Helper for type annotation
Any = object
