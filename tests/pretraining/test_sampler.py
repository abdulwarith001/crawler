"""
Unit tests for GPTSampler module.
"""

import pytest
from llm.dataloader.sampler import GPTSampler


def test_gpt_sampler_sequential():
    sample_data = list(range(10))
    sampler = GPTSampler(sample_data, shuffle=False)

    assert len(sampler) == 10
    indices = list(sampler)
    assert indices == list(range(10))


def test_gpt_sampler_deterministic_seed():
    sample_data = list(range(100))

    sampler_1 = GPTSampler(sample_data, shuffle=True, seed=42)
    sampler_2 = GPTSampler(sample_data, shuffle=True, seed=42)

    indices_1 = list(sampler_1)
    indices_2 = list(sampler_2)

    assert len(indices_1) == 100
    assert indices_1 == indices_2  # 100% deterministic identical match!


def test_gpt_sampler_epoch_mutation():
    sample_data = list(range(50))

    sampler = GPTSampler(sample_data, shuffle=True, seed=42, epoch=0)
    indices_epoch_0 = list(sampler)

    sampler.set_epoch(1)
    indices_epoch_1 = list(sampler)

    assert indices_epoch_0 != indices_epoch_1
