import json
import pytest
from llm.sft.data.constraints.synthetic_constraints import generate_dataset
from llm.sft.data.constraints.validator import ConstraintValidator
from llm.sft.data.constraints.models import ExampleRecord


def test_default_target_is_exact():
    records = generate_dataset(target=500, seed=42)
    assert len(records) == 500


def test_records_have_expected_structure():
    records = generate_dataset(target=100, seed=42)
    for record in records:
        assert record["id"]
        assert record["messages"]
        assert record["messages"][-1]["role"] == "assistant"
        assert record["metadata"]["generator"] == "nylon_synthetic_constraints"


def test_generation_is_deterministic():
    a = generate_dataset(target=100, seed=42)
    b = generate_dataset(target=100, seed=42)
    assert a == b


def test_generation_changes_with_seed():
    a = generate_dataset(target=100, seed=42)
    b = generate_dataset(target=100, seed=43)
    assert a != b


def test_json_examples_are_valid():
    records = generate_dataset(target=500, seed=42)
    for record in records:
        if record["metadata"]["category"] == "json":
            json.loads(record["messages"][-1]["content"])


def test_large_generation_4500():
    records = generate_dataset(target=4500, seed=42)
    assert len(records) == 4500
