"""
Unit tests for Vocabulary builder and statistics tracking.
"""

import pytest
from llm.tokenizer.vocabulary import Vocabulary


def test_special_tokens_registration():
    specials = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask animate>".replace(" animate", "")]
    vocab = Vocabulary(special_tokens=specials)

    # Verify special tokens get assigned starting from ID 0
    assert vocab.get_id(b"<pad>") == 0
    assert vocab.get_id(b"<unk>") == 1
    assert vocab.get_id(b"<bos>") == 2
    assert vocab.get_id(b"<eos>") == 3
    assert vocab.get_id(b"<mask>") == 4

    assert vocab.is_special(0)
    assert vocab.get_special_token_str(0) == "<pad>"


def test_base_byte_tokens():
    specials = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>"]
    vocab = Vocabulary(special_tokens=specials)

    # Base byte tokens (0..255) must be present
    for b in range(256):
        byte_tok = bytes([b])
        assert byte_tok in vocab
        assert vocab.get_id(byte_tok) is not None

    # Total size should be len(specials) + 256
    assert len(vocab) == len(specials) + 256


def test_add_subword_token_and_stats():
    vocab = Vocabulary(special_tokens=["<pad>"])
    
    # Add a custom subword token
    token = b"python"
    assigned_id = vocab.add_token(token, count=150)

    assert vocab.get_id(token) == assigned_id
    assert vocab.get_token(assigned_id) == token
    
    stats = vocab.get_stats()
    assert stats["total_vocab_size"] == 1 + 256 + 1
    assert stats["bpe_merged_tokens_count"] == 1
    assert stats["top_10_most_frequent"][0]["token"] == "python"
    assert stats["top_10_most_frequent"][0]["count"] == 150
