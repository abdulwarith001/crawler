"""
Unit tests for WarmupScheduler, WarmupCosineScheduler, ConstantScheduler, PolynomialScheduler, SchedulerFactory, and Checkpointing.
"""

import math
import pytest
import torch
from torch.optim import SGD

from llm.scheduler.config import SchedulerConfig
from llm.scheduler.constant_scheduler import ConstantScheduler
from llm.scheduler.cosine_scheduler import WarmupCosineScheduler
from llm.scheduler.exceptions import InvalidSchedulerError
from llm.scheduler.polynomial_scheduler import PolynomialScheduler
from llm.scheduler.scheduler_factory import SchedulerFactory
from llm.scheduler.statistics import SchedulerStatistics
from llm.scheduler.validator import validate_scheduler_config
from llm.scheduler.warmup_scheduler import WarmupScheduler


def test_warmup_scheduler_linear():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([param], lr=1e-3)

    scheduler = WarmupScheduler(optimizer=optimizer, warmup_steps=10, min_learning_rate=0.0)

    # Step 0
    assert scheduler.get_last_lr()[0] == 1e-3

    # Step 5 (halfway warmup)
    lrs = scheduler.step(step=5)
    assert abs(lrs[0] - 5e-4) < 1e-6

    # Step 10 (end of warmup)
    lrs = scheduler.step(step=10)
    assert abs(lrs[0] - 1e-3) < 1e-6


def test_warmup_cosine_scheduler():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([param], lr=3e-4)

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        max_learning_rate=3e-4,
        min_learning_rate=3e-5,
        warmup_steps=100,
        total_training_steps=1000,
    )

    # Step 100 (Peak max_lr)
    lrs = scheduler.step(step=100)
    assert abs(lrs[0] - 3e-4) < 1e-6

    # Step 550 (Midpoint decay)
    lrs = scheduler.step(step=550)
    expected_mid_lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * 0.5))
    assert abs(lrs[0] - expected_mid_lr) < 1e-6

    # Step 1000 (Floor min_lr)
    lrs = scheduler.step(step=1000)
    assert abs(lrs[0] - 3e-5) < 1e-6


def test_constant_scheduler():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([param], lr=1e-3)

    scheduler = ConstantScheduler(optimizer=optimizer)

    for step in [1, 50, 1000]:
        lrs = scheduler.step(step=step)
        assert lrs[0] == 1e-3


def test_polynomial_scheduler():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([param], lr=1e-3)

    scheduler = PolynomialScheduler(
        optimizer=optimizer,
        max_learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=0,
        total_training_steps=100,
        power=2.0,
    )

    # Step 50 (Halfway decay with power 2 -> (1 - 0.5)^2 = 0.25)
    lrs = scheduler.step(step=50)
    expected_lr = 1e-4 + (1e-3 - 1e-4) * 0.25
    assert abs(lrs[0] - expected_lr) < 1e-6


def test_scheduler_factory():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([param], lr=3e-4)

    sched_cosine = SchedulerFactory.create(optimizer=optimizer, strategy="warmup_cosine")
    assert isinstance(sched_cosine, WarmupCosineScheduler)

    sched_constant = SchedulerFactory.create(optimizer=optimizer, strategy="constant")
    assert isinstance(sched_constant, ConstantScheduler)

    sched_poly = SchedulerFactory.create(optimizer=optimizer, strategy="polynomial")
    assert isinstance(sched_poly, PolynomialScheduler)


def test_scheduler_checkpoint_save_restore():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer_1 = SGD([param], lr=3e-4)

    scheduler_1 = WarmupCosineScheduler(
        optimizer=optimizer_1,
        max_learning_rate=3e-4,
        min_learning_rate=3e-5,
        warmup_steps=100,
        total_training_steps=1000,
    )

    scheduler_1.step(step=500)
    state = scheduler_1.state_dict()

    assert state["last_step"] == 500

    optimizer_2 = SGD([param], lr=3e-4)
    scheduler_2 = WarmupCosineScheduler(optimizer=optimizer_2)
    scheduler_2.load_state_dict(state)

    assert scheduler_2.last_step == 500
    assert optimizer_2.param_groups[0]["lr"] == scheduler_1.get_last_lr()[0]


def test_scheduler_validation():
    valid_config = SchedulerConfig(max_learning_rate=3e-4, min_learning_rate=3e-5)
    assert validate_scheduler_config(valid_config) is True

    with pytest.raises(InvalidSchedulerError):
        SchedulerConfig(max_learning_rate=3e-5, min_learning_rate=3e-4)
