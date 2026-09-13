"""
Unit tests for Tokenizer serialization and model loading.
"""

import os
import tempfile
import pytest
from llm.tokenizer.config import TokenizerConfig
from llm.tokenizer.tokenizer import Tokenizer


def test_serialization_and_reloading():
    corpus_text = (
        "Building a production-quality tokenizer training engine from scratch in Python!\n"
        "No huggingface, no sentencepiece, zero third-party tokenizer dependencies.\n"
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        corpus_path = os.path.join(tmp_dir, "corpus.txt")
        model_dir = os.path.join(tmp_dir, "saved_tokenizer_model")

        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write(corpus_text)

        config = TokenizerConfig(vocab_size=320, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<mask animate>".replace(" animate", "")])
        tokenizer = Tokenizer(config=config)

        # Train model
        tokenizer.train(corpus_path)

        # Save artifacts
        tokenizer.save(model_dir)

        # Verify artifacts exist
        assert os.path.exists(os.path.join(model_dir, "tokenizer.json"))
        assert os.path.exists(os.path.join(model_dir, "vocab.json"))
        assert os.path.exists(os.path.join(model_dir, "merges.txt"))
        assert os.path.exists(os.path.join(model_dir, "metadata.json"))

        # Reload tokenizer without training
        reloaded_tokenizer = Tokenizer.load(model_dir)

        test_sentence = "<bos>Building a production-quality tokenizer!<eos>"
        
        orig_ids = tokenizer.encode(test_sentence)
        reloaded_ids = reloaded_tokenizer.encode(test_sentence)

        assert orig_ids == reloaded_ids
        assert reloaded_tokenizer.decode(reloaded_ids) == test_sentence
