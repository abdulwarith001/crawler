"""
Unit tests for Exact 50,000 Target & 35/30/25/10 Pillar Distribution.
"""

from collections import defaultdict
from llm.sft.data.config import SFTDataPipelineConfig, PillarConfig, SourceConfig
from llm.sft.data.models import SFTSample, SFTMessage
from llm.sft.data.sampling.sampler import MixtureSampler


def test_mixture_sampler_exact_50k_allocation():
    cfg = SFTDataPipelineConfig.load("config/yaml/sft_data.yaml")
    sampler = MixtureSampler(cfg)

    # Mock candidate pools
    candidates = defaultdict(list)
    pillars = ["code", "reasoning", "conversation", "constraints"]
    for p in pillars:
        for i in range(25000):
            candidates[p].append(SFTSample.create(
                source_name=f"{p}_src",
                source_id=f"rec_{i}",
                pillar=p,  # type: ignore
                messages=[
                    SFTMessage(role="user", content=f"Prompt {p} {i}"),
                    SFTMessage(role="assistant", content=f"Response {p} {i}"),
                ]
            ))

    selected, report = sampler.sample_mixture(candidates, target_total=50000)

    assert len(selected) == 50000
    assert report["pillar_targets"]["code"] == 17500
    assert report["pillar_targets"]["reasoning"] == 15000
    assert report["pillar_targets"]["conversation"] == 12500
    assert report["pillar_targets"]["constraints"] == 5000

    assert report["pillar_actual"]["code"] == 17500
    assert report["pillar_actual"]["reasoning"] == 15000
    assert report["pillar_actual"]["conversation"] == 12500
    assert report["pillar_actual"]["constraints"] == 5000
