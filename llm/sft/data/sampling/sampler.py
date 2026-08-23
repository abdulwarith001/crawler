"""
Deterministic SFT Mixture Sampler.

Enforces pillar mixture weights, per-source caps, and deterministic random seed selection
from persistent curated candidate pools.
"""

from collections import defaultdict
import random
from typing import Any, Dict, List, Optional, Tuple
from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.models import SFTSample, PillarType


class MixtureSampler:
    """
    Samples candidate pools into target mixture quotas deterministically.
    """

    def __init__(self, config: SFTDataPipelineConfig) -> None:
        self.config = config

    def sample_mixture(
        self,
        candidates_by_pillar: Dict[PillarType, List[SFTSample]],
        target_total: Optional[int] = None,
    ) -> Tuple[List[SFTSample], Dict[str, Any]]:
        """
        Sample candidates according to configured pillar weights and source quotas.
        
        Returns:
            (selected_samples, sampling_report)
        """
        target_size = target_total or self.config.target_examples
        rng = random.Random(self.config.seed)

        selected_samples: List[SFTSample] = []
        sampling_report: Dict[str, Any] = {
            "target_total": target_size,
            "seed": self.config.seed,
            "pillar_targets": {},
            "pillar_actual": {},
            "source_actual": defaultdict(int),
            "shortfalls": {},
        }

        # Calculate exact target per pillar
        remaining_target = target_size
        sorted_pillars = sorted(self.config.pillars.keys())
        
        pillar_targets: Dict[str, int] = {}
        for idx, p_name in enumerate(sorted_pillars):
            p_cfg = self.config.pillars[p_name]
            if idx == len(sorted_pillars) - 1:
                # Assign remainder to last pillar to guarantee exact sum
                quota = remaining_target
            else:
                quota = int(round(target_size * p_cfg.weight))
                remaining_target -= quota
            pillar_targets[p_name] = quota

        sampling_report["pillar_targets"] = pillar_targets

        for p_name, p_quota in pillar_targets.items():
            pool = list(candidates_by_pillar.get(p_name, []))  # type: ignore
            
            # Sort deterministically by quality_score (descending), then ID
            pool.sort(key=lambda s: (-s.quality_score, s.id))

            # Group candidates by source
            by_source: Dict[str, List[SFTSample]] = defaultdict(list)
            for s in pool:
                by_source[s.provenance.source_name].append(s)

            # Resolve per-source caps
            p_cfg = self.config.pillars.get(p_name)
            source_caps = {}
            if p_cfg:
                for sc in p_cfg.sources:
                    source_caps[sc.name] = sc.max_quota

            # Interleaved stratified selection across sources
            selected_for_pillar: List[SFTSample] = []
            source_ptrs = {s_name: 0 for s_name in by_source}
            source_counts = {s_name: 0 for s_name in by_source}

            while len(selected_for_pillar) < p_quota and any(source_ptrs[sn] < len(by_source[sn]) for sn in by_source):
                for sn in list(by_source.keys()):
                    if len(selected_for_pillar) >= p_quota:
                        break
                    ptr = source_ptrs[sn]
                    cap = source_caps.get(sn, p_quota)
                    if ptr < len(by_source[sn]) and source_counts[sn] < cap:
                        sample = by_source[sn][ptr]
                        source_ptrs[sn] += 1
                        source_counts[sn] += 1
                        selected_for_pillar.append(sample)
                    elif ptr < len(by_source[sn]):
                        source_ptrs[sn] += 1

            sampling_report["pillar_actual"][p_name] = len(selected_for_pillar)
            for sn, cnt in source_counts.items():
                sampling_report["source_actual"][sn] += cnt

            if len(selected_for_pillar) < p_quota:
                shortfall = p_quota - len(selected_for_pillar)
                sampling_report["shortfalls"][p_name] = shortfall
                print(f"⚠️ [Sampler] Shortfall in pillar '{p_name}': requested {p_quota:,}, got {len(selected_for_pillar):,} (short by {shortfall:,})")

            selected_samples.extend(selected_for_pillar)

        # Deterministically shuffle final combined mixture with seed
        rng.shuffle(selected_samples)

        sampling_report["total_selected"] = len(selected_samples)
        sampling_report["source_actual"] = dict(sampling_report["source_actual"])
        return selected_samples, sampling_report


# Type annotation helper
Optional_int = int
