"""
Unit tests for Production Dataset Contract Invariants.
"""

import pytest
from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.contract import DatasetContractValidator, ContractViolationError
from llm.sft.data.models import SFTSample, SFTMessage


def test_contract_validator_rejects_empty_assistant():
    cfg = SFTDataPipelineConfig()
    validator = DatasetContractValidator(cfg)

    bad_sample = SFTSample.create(
        source_name="test_source",
        source_id="item_01",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="Hello world"),
            SFTMessage(role="assistant", content="   "),
        ]
    )

    with pytest.raises(ContractViolationError, match="empty assistant response"):
        validator.validate_samples([bad_sample])


def test_contract_validator_rejects_invalid_roles():
    cfg = SFTDataPipelineConfig()
    validator = DatasetContractValidator(cfg)

    bad_sample = SFTSample.create(
        source_name="test_source",
        source_id="item_02",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="Hello world"),
            SFTMessage(role="bot", content="Invalid role name"),  # type: ignore
        ]
    )

    with pytest.raises(ContractViolationError, match="invalid role"):
        validator.validate_samples([bad_sample])


def test_contract_validator_rejects_target_count_mismatch():
    cfg = SFTDataPipelineConfig(target_examples=50000)
    validator = DatasetContractValidator(cfg)

    valid_sample = SFTSample.create(
        source_name="test_source",
        source_id="item_03",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="Hello world"),
            SFTMessage(role="assistant", content="Hello! How can I help?"),
        ]
    )

    with pytest.raises(ContractViolationError, match="Exact target mismatch"):
        validator.validate_samples([valid_sample], target_total=50000, is_final=True)


def test_contract_validator_accepts_valid_dataset():
    cfg = SFTDataPipelineConfig(target_examples=2)
    validator = DatasetContractValidator(cfg)

    s1 = SFTSample.create(
        source_name="test_source",
        source_id="item_01",
        pillar="code",
        messages=[
            SFTMessage(role="user", content="Write quicksort."),
            SFTMessage(role="assistant", content="Here is quicksort implementation in Python."),
        ]
    )
    s2 = SFTSample.create(
        source_name="test_source",
        source_id="item_02",
        pillar="reasoning",
        messages=[
            SFTMessage(role="user", content="Solve 2x + 4 = 10."),
            SFTMessage(role="assistant", content="Subtract 4: 2x = 6. Divide by 2: x = 3."),
        ]
    )

    report = validator.validate_samples([s1, s2], target_total=2, is_final=True)
    assert report["status"] == "verified_contract_pass"
    assert report["total_samples"] == 2
