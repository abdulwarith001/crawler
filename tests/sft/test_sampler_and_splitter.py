"""
Unit tests for Deterministic Mixture Sampler and Leakage-Safe Splitter.
"""

import pytest
from llm.sft.data.config import SFTDataPipelineConfig, PillarConfig, SourceConfig
from llm.sft.data.models import SFTSample, SFTMessage
from llm.sft.data.sampling.sampler import MixtureSampler
from llm.sft.data.splitting.splitter import LeakageSafeSplitter


def _create_sample_pool(pillar: str, count: int) -> list:
    samples = []
    for i in range(count):
        samples.append(SFTSample.create(
            source_name=f"{pillar}_src",
            source_id=str(i),
            pillar=pillar,  # type: ignore
            messages=[
                SFTMessage(role="user", content=f"User question {pillar} {i}"),
                SFTMessage(role="assistant", content=f"Assistant answer {pillar} {i}"),
            ]
        ))
    return samples


def test_mixture_sampler_proportions():
    cfg = SFTDataPipelineConfig(
        target_examples=100,
        seed=42,
        pillars={
            "code": PillarConfig(name="code", weight=0.35, sources=[SourceConfig(name="code_src", pillar="code")]),
            "reasoning": PillarConfig(name="reasoning", weight=0.30, sources=[SourceConfig(name="reasoning_src", pillar="reasoning")]),
            "conversation": PillarConfig(name="conversation", weight=0.25, sources=[SourceConfig(name="conversation_src", pillar="conversation")]),
            "constraints": PillarConfig(name="constraints", weight=0.10, sources=[SourceConfig(name="constraints_src", pillar="constraints")]),
        }
    )

    candidate_pools = {
        "code": _create_sample_pool("code", 100),
        "reasoning": _create_sample_pool("reasoning", 100),
        "conversation": _create_sample_pool("conversation", 100),
        "constraints": _create_sample_pool("constraints", 100),
    }

    sampler = MixtureSampler(cfg)
    selected, report = sampler.sample_mixture(candidate_pools, target_total=100)

    assert len(selected) == 100
    assert report["pillar_actual"]["code"] == 35
    assert report["pillar_actual"]["reasoning"] == 30
    assert report["pillar_actual"]["conversation"] == 25
    assert report["pillar_actual"]["constraints"] == 10


def test_leakage_safe_splitter():
    splitter = LeakageSafeSplitter(validation_ratio=0.10, seed=42)
    samples = _create_sample_pool("code", 100)

    train, val, stats = splitter.split_dataset(samples)

    assert len(train) + len(val) == 100
    assert len(val) >= 9 and len(val) <= 12
    # Verify no overlap between train and val
    train_ids = {s.id for s in train}
    val_ids = {s.id for s in val}
    assert len(train_ids.intersection(val_ids)) == 0
