"""
Unit tests for Encoder, Decoder, and Tokenizer Facade APIs.
"""

import tempfile
import pytest
from llm.tokenizer.config import TokenizerConfig
from llm.tokenizer.tokenizer import Tokenizer


def test_tokenizer_train_encode_decode():
    corpus_text = (
        "Hello world! This is a test for our production BPE Tokenizer.\n"
        "Tokenizer engine in Python 3.12 works cleanly and quickly!\n"
    )

    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as f:
        f.write(corpus_text)
        temp_path = f.name

    config = TokenizerConfig(vocab_size=300, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"])
    tokenizer = Tokenizer(config=config)

    # Train
    stats = tokenizer.train(temp_path)
    assert stats["final_vocab_size"] <= 300

    # Encode
    test_str = "Hello world! Tokenizer test."
    ids = tokenizer.encode(test_str)
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)

    # Decode
    decoded_str = tokenizer.decode(ids)
    assert decoded_str == test_str


def test_special_token_encoding_decoding():
    config = TokenizerConfig(vocab_size=270, special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"])
    tokenizer = Tokenizer(config=config)
    
    # Simple training
    word_counts = {(b'a', b'b'): 10}
    tokenizer.vocab.add_token(b'ab', count=10)
    tokenizer.merges = [(b'a', b'b')]
    tokenizer._init_codecs()

    test_input = "<bos>ab<eos>"
    ids = tokenizer.encode(test_input, allowed_special=True)
    
    # Check that <bos> (ID 2) and <eos> (ID 3) are present in IDs
    bos_id = tokenizer.vocab.get_id(b"<bos>")
    eos_id = tokenizer.vocab.get_id(b"<eos>")
    assert bos_id in ids
    assert eos_id in ids

    decoded_with_special = tokenizer.decode(ids, skip_special_tokens=False)
    assert decoded_with_special == "<bos>ab<eos>"

    decoded_without_special = tokenizer.decode(ids, skip_special_tokens=True)
    assert decoded_without_special == "ab"
