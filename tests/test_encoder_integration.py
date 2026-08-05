"""
Integration tests for Corpus Encoder pipeline, metadata generator, and CLI.
"""

import json
import os
import struct
import tempfile
import pytest
from cli.encode_corpus import main, validate_inputs
from llm.encoder.exceptions import (
    CorpusNotFoundError,
    InvalidSplitError,
    TokenizerNotFoundError,
)
from llm.encoder.metadata_generator import MetadataGenerator, compute_file_sha256
from llm.tokenizer.tokenizer import Tokenizer


def test_metadata_generator_and_sha256():
    with tempfile.TemporaryDirectory() as tmp_dir:
        sample_file = os.path.join(tmp_dir, "sample.txt")
        with open(sample_file, "w", encoding="utf-8") as f:
            f.write("Deterministic SHA-256 test content line.\n")

        hash_str = compute_file_sha256(sample_file)
        assert isinstance(hash_str, str)
        assert len(hash_str) == 64

        gen = MetadataGenerator()
        stats = {
            "corpus_path": sample_file,
            "tokenizer_path": tmp_dir,
            "vocab_size": 32000,
            "dtype": "uint16",
            "train_split": 0.95,
            "seed": 42,
            "total_documents": 10,
            "skipped_documents": 0,
            "total_tokens": 150,
            "train_tokens": 142,
            "val_tokens": 8,
            "average_tokens_per_document": 15.0,
            "encoding_time_seconds": 0.05,
        }

        meta = gen.generate_and_save(tmp_dir, stats)
        assert meta["corpus_sha256"] == hash_str
        assert os.path.exists(os.path.join(tmp_dir, "metadata.json"))


def test_validation_exceptions():
    with pytest.raises(CorpusNotFoundError):
        validate_inputs("non_existent_corpus_xyz.txt", "models/tokenizer", "data", 0.95)

    with pytest.raises(TokenizerNotFoundError):
        with tempfile.NamedTemporaryFile("w+", delete=False) as tmp:
            tmp.write("hello")
            tmp_path = tmp.name
        try:
            validate_inputs(tmp_path, "non_existent_tokenizer_dir", "data", 0.95)
        finally:
            os.unlink(tmp_path)

    with pytest.raises(InvalidSplitError):
        with tempfile.NamedTemporaryFile("w+", delete=False) as tmp:
            tmp.write("hello")
            tmp_path = tmp.name
        try:
            validate_inputs(tmp_path, "models/tokenizer", "data", 1.5)
        finally:
            os.unlink(tmp_path)


def test_end_to_end_cli_encoding():
    model_dir = "models/tokenizer"
    if not os.path.exists(model_dir):
        pytest.skip("Trained tokenizer model not found in models/tokenizer")

    corpus_text = (
        "def hello_world(): return 42\n"
        "const [state, setState] = useState(null);\n"
        "import React from 'react';\n"
        "https://dev.to/article/123\n"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        corpus_path = os.path.join(tmp_dir, "dev_to_corpus.txt")
        out_data_dir = os.path.join(tmp_dir, "data")

        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write(corpus_text)

        cli_args = [
            "--corpus", corpus_path,
            "--tokenizer", model_dir,
            "--output", out_data_dir,
            "--train-split", "0.75",
            "--seed", "42",
            "--verbose",
            "--stats",
        ]

        exit_code = main(cli_args)
        assert exit_code == 0

        train_bin = os.path.join(out_data_dir, "train.bin")
        val_bin = os.path.join(out_data_dir, "validation.bin")
        metadata_json = os.path.join(out_data_dir, "metadata.json")

        assert os.path.exists(train_bin)
        assert os.path.exists(val_bin)
        assert os.path.exists(metadata_json)

        # Read back metadata
        with open(metadata_json, "r", encoding="utf-8") as f:
            meta = json.load(f)

        assert meta["total_documents"] == 4
        assert meta["total_tokens"] > 0
        assert meta["train_tokens"] + meta["validation_tokens"] == meta["total_tokens"]
        assert meta["dtype"] == "uint16"

        # Verify reading back binary tokens matches token counts
        with open(train_bin, "rb") as f:
            train_bytes = f.read()
        
        with open(val_bin, "rb") as f:
            val_bytes = f.read()

        train_read_tokens = len(train_bytes) // 2
        val_read_tokens = len(val_bytes) // 2

        assert train_read_tokens == meta["train_tokens"]
        assert val_read_tokens == meta["validation_tokens"]
