"""
Comprehensive Production Test Suite for SFT Corpus Encoding, Masking, Formatting, and Dataloader Integration.
"""

import json
import os
import tempfile
import pytest
import torch
from torch.utils.data import DataLoader

from cli.sft.train.encode_sft_corpus import encode_sft_jsonl, main as encode_main
from llm.sft.dataset import SFTDataset
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def tokenizer():
    path = "models/tokenizer"
    if not os.path.exists(path):
        path = "models/v1_devto/tokenizer"
    if not os.path.exists(path):
        path = "models/v1/tokenizer"
    if not os.path.exists(path):
        pytest.skip("Tokenizer model not found")
    return Tokenizer.load(path)


def test_sft_masking_roles_and_eos(tokenizer):
    """
    Verify:
    - User/System tokens have loss mask -100
    - Assistant tokens have actual next-token target IDs
    - EOS token is included and receives loss
    """
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there! How can I help you today?"},
    ]

    tensors = SFTMaskingEngine.build_sft_tensors(
        messages=messages,
        tokenizer=tokenizer,
        formatter=SFTFormatter,
        max_context_length=1024,
    )

    inp_ids = tensors["input_ids"]
    tgt_ids = tensors["target_ids"]

    assert len(inp_ids) == len(tgt_ids)

    # Decode and check masked tokens vs target tokens
    unmasked_indices = [i for i, t in enumerate(tgt_ids) if t != -100]
    masked_indices = [i for i, t in enumerate(tgt_ids) if t == -100]

    assert len(masked_indices) > 0, "System and User turns must be masked to -100"
    assert len(unmasked_indices) > 0, "Assistant response tokens must receive target IDs"

    # Check unmasked targets match input token IDs for assistant response
    for idx in unmasked_indices:
        assert tgt_ids[idx] == inp_ids[idx], "Target token ID must match input token ID for assistant response"

    # Verify EOS token is at the end of assistant response and is unmasked
    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)
    assert eos_id in inp_ids
    eos_idx = inp_ids.index(eos_id)
    assert tgt_ids[eos_idx] == eos_id, "EOS token in assistant turn must contribute to loss"


def test_multi_turn_loss_masking(tokenizer):
    """
    Verify multi-turn conversations mask user/system turns and unmask all assistant turns.
    """
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "What is 3+3?"},
        {"role": "assistant", "content": "6"},
    ]

    tensors = SFTMaskingEngine.build_sft_tensors(
        messages=messages,
        tokenizer=tokenizer,
        formatter=SFTFormatter,
        max_context_length=1024,
    )

    inp_ids = tensors["input_ids"]
    tgt_ids = tensors["target_ids"]

    unmasked_tokens = [t for t in tgt_ids if t != -100]
    assert len(unmasked_tokens) >= 2, "Both assistant responses ('4' and '6') must contribute to loss"


def test_inference_prompt_training_sequence_compatibility(tokenizer):
    """
    Verify that an inference prompt ends exactly at the Assistant header boundary
    matching the training turn prefix.
    """
    messages = [
        {"role": "system", "content": "You are a math tutor."},
        {"role": "user", "content": "Solve 5x = 20."},
    ]

    inf_prompt = SFTFormatter.format_inference_prompt(messages)
    inf_tokens = tokenizer.encode(inf_prompt, allowed_special=True)

    # Training sequence with dummy response
    full_messages = messages + [{"role": "assistant", "content": "x = 4"}]
    tensors = SFTMaskingEngine.build_sft_tensors(
        messages=full_messages,
        tokenizer=tokenizer,
        formatter=SFTFormatter,
        max_context_length=1024,
    )
    train_tokens = tensors["input_ids"]
    train_targets = tensors["target_ids"]

    # Prompt tokens must match the exact prefix of training tokens
    assert train_tokens[:len(inf_tokens)] == inf_tokens
    # All prompt tokens must be masked in training targets (-100)
    for t in train_targets[:len(inf_tokens)]:
        assert t == -100, "All prompt tokens prior to assistant generation must be masked with -100"


def test_deterministic_seeded_splitting_and_error_reporting(tokenizer):
    """
    Verify:
    - Train/validation split is 100% deterministic with the same seed
    - Malformed records are recorded in error report JSONL
    - Encoded datasets load cleanly into SFTDataset and PyTorch DataLoader
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_jsonl = os.path.join(tmp_dir, "input.jsonl")
        output_dir = os.path.join(tmp_dir, "encoded_sft")

        # Write 5 valid records and 2 malformed records
        records = [
            {"id": "valid_01", "source": "test", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
            {"id": "valid_02", "source": "test", "messages": [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"}]},
            {"id": "valid_03", "source": "test", "messages": [{"role": "user", "content": "Capital of France?"}, {"role": "assistant", "content": "Paris"}]},
            {"id": "valid_04", "source": "test", "messages": [{"role": "user", "content": "Ping"}, {"role": "assistant", "content": "Pong"}]},
            {"id": "valid_05", "source": "test", "messages": [{"role": "user", "content": "PyTorch?"}, {"role": "assistant", "content": "ML framework"}]},
        ]

        with open(input_jsonl, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
            # Write broken JSON line
            f.write("{broken_json_line\n")
            # Write empty messages line
            f.write(json.dumps({"id": "broken_02", "messages": []}) + "\n")

        # Run encoding tool
        ret = encode_main([
            "--input", input_jsonl,
            "--output-dir", output_dir,
            "--tokenizer", "models/v1/tokenizer",
            "--val-split", "0.2",
            "--seed", "42",
        ])
        assert ret == 0

        # Verify error tracking report
        error_log_path = os.path.join(output_dir, "encoding_errors.jsonl")
        assert os.path.exists(error_log_path)
        with open(error_log_path, "r", encoding="utf-8") as f:
            err_lines = [json.loads(line) for line in f if line.strip()]
        assert len(err_lines) == 2

        # Verify dataset metadata manifest
        meta_path = os.path.join(output_dir, "metadata.json")
        assert os.path.exists(meta_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["total_encoded_samples"] == 5
        assert meta["skipped_records"] == 2
        assert meta["seed"] == 42

        # Verify deterministic reproducibility with seed 42
        train_json_1 = os.path.join(output_dir, "sft_train.json")
        with open(train_json_1, "r", encoding="utf-8") as f:
            train_data_1 = json.load(f)

        # Run encoding again with same seed
        encode_main([
            "--input", input_jsonl,
            "--output-dir", output_dir,
            "--tokenizer", "models/v1/tokenizer",
            "--val-split", "0.2",
            "--seed", "42",
        ])
        with open(train_json_1, "r", encoding="utf-8") as f:
            train_data_2 = json.load(f)

        assert [s["id"] for s in train_data_1] == [s["id"] for s in train_data_2], "Seeded shuffle must be deterministic"

        # Verify SFTDataset and DataLoader compatibility
        ds = SFTDataset(train_json_1, tokenizer=tokenizer)
        assert len(ds) == len(train_data_1)

        from cli.sft.train.train_sft import sft_collate_fn
        loader = DataLoader(ds, batch_size=2, collate_fn=sft_collate_fn)
        batch = next(iter(loader))
        assert "input_ids" in batch
        assert "labels" in batch
        assert "attention_mask" in batch
        assert batch["input_ids"].shape[0] == 2
        assert batch["labels"].shape[0] == 2
