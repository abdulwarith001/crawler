"""
Master SFT Deduplication Engine.
"""

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple
from llm.sft.data.config import DedupConfig
from llm.sft.data.models import SFTSample
from llm.sft.data.dedup.exact import ExactDeduplicator
from llm.sft.data.dedup.minhash import MinHashDeduplicator


@dataclass
class DedupStats:
    total_checked: int = 0
    exact_conversation_duplicates: int = 0
    exact_prompt_duplicates: int = 0
    near_duplicates_removed: int = 0
    cross_pillar_duplicates_removed: int = 0
    retained_unique: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class SFTDedupEngine:
    """
    Coordinates global multi-level deduplication across exact and MinHash layers.
    Guarantees no duplicate survives across different sources or pillars.
    """

    def __init__(self, config: DedupConfig) -> None:
        self.config = config
        self.exact_dedup = ExactDeduplicator()
        self.minhash_dedup = MinHashDeduplicator(
            num_perm=config.minhash_num_perm,
            threshold=config.jaccard_threshold,
        )
        self.stats = DedupStats()

    def process_sample(self, sample: SFTSample) -> Tuple[bool, str]:
        """
        Check and index an SFTSample for duplicates across the global universe.
        
        Returns:
            (is_unique, reason)
        """
        self.stats.total_checked += 1

        # 1. Exact full-dialogue & prompt check with provenance
        is_exact_dup, exact_reason = self.exact_dedup.is_duplicate(
            sample,
            check_prompt=self.config.exact_prompt,
        )
        if is_exact_dup and exact_reason:
            if "exact_conversation" in exact_reason:
                self.stats.exact_conversation_duplicates += 1
            else:
                self.stats.exact_prompt_duplicates += 1

            if sample.pillar not in exact_reason:
                self.stats.cross_pillar_duplicates_removed += 1

            sample.provenance.record_transformation(f"rejected_{exact_reason}")
            return False, exact_reason

        # 2. Near-duplicate check via MinHash/LSH
        if self.config.near_duplicate_minhash:
            full_text = " ".join(m.content for m in sample.messages)
            if self.minhash_dedup.is_near_duplicate(sample.id, full_text):
                self.stats.near_duplicates_removed += 1
                sample.provenance.record_transformation("rejected_near_duplicate_minhash")
                return False, "near_duplicate_minhash"

        # Register unique sample in global indexes
        self.exact_dedup.add(sample)
        self.stats.retained_unique += 1
        return True, "unique"
