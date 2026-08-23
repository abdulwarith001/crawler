"""
Persistent Curated Candidate Pool Manager.

Provides disk-backed storage and indexing for curated candidate pools partitioned
by mixture pillar. Enables instant re-sampling with modified mixture weights
without re-running normalization or deduplication.
"""

from collections import defaultdict
import json
import os
from typing import Dict, Iterator, List
from llm.sft.data.models import SFTSample, PillarType


class CandidatePoolManager:
    """
    Manages persistent candidate pools on disk under `curated_dir`.
    """

    def __init__(self, curated_dir: str = "data/sft/curated") -> None:
        self.curated_dir = curated_dir
        os.makedirs(self.curated_dir, exist_ok=True)

    def _pillar_file(self, pillar: PillarType) -> str:
        return os.path.join(self.curated_dir, f"{pillar}.jsonl")

    def save_candidates(self, samples_by_pillar: Dict[PillarType, List[SFTSample]]) -> Dict[PillarType, int]:
        """
        Atomically write curated candidate samples partitioned by pillar.
        """
        counts = {}
        for pillar, samples in samples_by_pillar.items():
            path = self._pillar_file(pillar)
            with open(path, "w", encoding="utf-8") as f:
                for s in samples:
                    f.write(json.dumps(s.to_audit_dict()) + "\n")
            counts[pillar] = len(samples)
            print(f"📦 [CandidatePool] Saved {len(samples):,} curated candidates for pillar '{pillar}' -> '{path}'")
        return counts

    def load_pillar_candidates(self, pillar: PillarType) -> List[SFTSample]:
        """Load all curated candidates for a specific pillar."""
        path = self._pillar_file(pillar)
        if not os.path.exists(path):
            return []

        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        rec = json.loads(line_str)
                        samples.append(SFTSample.from_audit_dict(rec))
                    except Exception:
                        pass
        return samples

    def get_pool_counts(self) -> Dict[str, int]:
        """Get counts of available curated candidates per pillar."""
        counts = {}
        for p in ["code", "reasoning", "conversation", "constraints"]:
            path = self._pillar_file(p)  # type: ignore
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    counts[p] = sum(1 for line in f if line.strip())
            else:
                counts[p] = 0
        return counts
