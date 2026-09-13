"""
Unit tests for BinarySerializer, DatasetSplitter, and CorpusEncoder pipeline.
"""

import os
import struct
import tempfile
import pytest
from llm.encoder.binary_serializer import BinarySerializer
from llm.encoder.config import EncoderConfig
from llm.encoder.corpus_encoder import CorpusEncoder
from llm.encoder.dataset_splitter import DatasetSplitter
from llm.tokenizer.tokenizer import Tokenizer


def test_binary_serializer_uint16_and_reading_back():
    tokens = [2, 692, 37, 31720, 45, 46, 3]  # All IDs < 65536 -> uint16

    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = os.path.join(tmp_dir, "test_uint16.bin")
        
        with BinarySerializer(bin_path, vocab_size=32000, buffer_size=4) as serializer:
            serializer.write_tokens(tokens)

        assert os.path.exists(bin_path)
        assert serializer.dtype_str == "uint16"
        assert serializer.written_tokens_count == len(tokens)
        assert os.path.getsize(bin_path) == len(tokens) * 2

        # Read back binary file
        with open(bin_path, "rb") as f:
            raw_bytes = f.read()

        read_back_ids = list(struct.unpack(f"<{len(tokens)}H", raw_bytes))
        assert read_back_ids == tokens


def test_binary_serializer_uint32():
    tokens = [100, 70000, 3]  # Contains ID >= 65536 -> uint32

    with tempfile.TemporaryDirectory() as tmp_dir:
        bin_path = os.path.join(tmp_dir, "test_uint32.bin")
        
        with BinarySerializer(bin_path, vocab_size=100000, buffer_size=10) as serializer:
            serializer.write_tokens(tokens)

        assert serializer.dtype_str == "uint32"
        assert os.path.getsize(bin_path) == len(tokens) * 4

        with open(bin_path, "rb") as f:
            raw_bytes = f.read()

        read_back_ids = list(struct.unpack(f"<{len(tokens)}I", raw_bytes))
        assert read_back_ids == tokens


def test_dataset_splitter_deterministic_seed():
    with tempfile.TemporaryDirectory() as tmp_dir:
        train_path_1 = os.path.join(tmp_dir, "train_1.bin")
        val_path_1 = os.path.join(tmp_dir, "val_1.bin")

        train_path_2 = os.path.join(tmp_dir, "train_2.bin")
        val_path_2 = os.path.join(tmp_dir, "val_2.bin")

        # Run 1 with seed=42
        s1_tr = BinarySerializer(train_path_1, vocab_size=32000)
        s1_val = BinarySerializer(val_path_1, vocab_size=32000)
        splitter_1 = DatasetSplitter(s1_tr, s1_val, train_split=0.8, seed=42)

        # Run 2 with seed=42
        s2_tr = BinarySerializer(train_path_2, vocab_size=32000)
        s2_val = BinarySerializer(val_path_2, vocab_size=32000)
        splitter_2 = DatasetSplitter(s2_tr, s2_val, train_split=0.8, seed=42)

        sample_docs = [[10, 20, 30], [40, 50], [60, 70, 80, 90], [100], [110, 120]]

        destinations_1 = [splitter_1.process_document(doc) for doc in sample_docs]
        destinations_2 = [splitter_2.process_document(doc) for doc in sample_docs]

        splitter_1.close()
        splitter_2.close()

        assert destinations_1 == destinations_2
        assert open(train_path_1, "rb").read() == open(train_path_2, "rb").read()
        assert open(val_path_1, "rb").read() == open(val_path_2, "rb").read()


def test_corpus_encoder_pipeline_integration():
    model_dir = "models/tokenizer"
    if not os.path.exists(model_dir):
        pytest.skip("Trained tokenizer model not found in models/tokenizer")

    tokenizer = Tokenizer.load(model_dir)

    corpus_content = (
        "def current_user(): return NextAuth()\n"
        "const [state, setState] = useState(null);\n"
        "import { useState } from 'react';\n"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        corpus_file = os.path.join(tmp_dir, "corpus.txt")
        out_dir = os.path.join(tmp_dir, "encoded_data")

        with open(corpus_file, "w", encoding="utf-8") as f:
            f.write(corpus_content)

        config = EncoderConfig(
            corpus_path=corpus_file,
            tokenizer_path=model_dir,
            output_dir=out_dir,
            train_split=0.66,
            seed=42,
            buffer_size=10,
        )

        encoder = CorpusEncoder(config=config, tokenizer=tokenizer)
        stats = encoder.encode()

        assert stats["total_documents"] == 3
        assert stats["total_tokens"] > 0
        assert os.path.exists(os.path.join(out_dir, "train.bin"))
        assert os.path.exists(os.path.join(out_dir, "validation.bin"))
