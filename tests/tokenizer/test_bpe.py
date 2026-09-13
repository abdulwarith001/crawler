"""
Unit tests for BPE merge algorithm and CorpusTrainer.
"""

import tempfile
import pytest
from llm.tokenizer.bpe import BPETrainer
from llm.tokenizer.config import TokenizerConfig
from llm.tokenizer.trainer import CorpusTrainer
from llm.tokenizer.vocabulary import Vocabulary


def test_bpe_merges_priority():
    # Initial vocab with special token
    vocab = Vocabulary(special_tokens=["<pad>"])
    initial_len = len(vocab)  # 1 + 256 = 257

    # Word counts containing 'hug' 10 times, 'hugs' 5 times, 'hu' 2 times
    word_counts = {
        (b'h', b'u', b'g'): 10,
        (b'h', b'u', b'g', b's'): 5,
        (b'h', b'u'): 2,
    }

    # Set target vocab size to initial_len + 2 merges
    trainer = BPETrainer(target_vocab_size=initial_len + 2)
    merges = trainer.train(word_counts, vocab)

    assert len(merges) == 2
    # First merge should be (b'h', b'u') with frequency 17 (highest)
    assert merges[0] == (b'h', b'u')
    # Second merge should be (b'hu', b'g') with frequency 15
    assert merges[1] == (b'hu', b'g')

    assert b'hu' in vocab
    assert b'hug' in vocab


def test_corpus_trainer_streaming():
    sample_text = (
        "low low low low low\n"
        "lower lower\n"
        "newest newest newest newest newest newest\n"
        "wider wider wider\n"
    )

    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as f:
        f.write(sample_text)
        temp_path = f.name

    config = TokenizerConfig(vocab_size=270, special_tokens=["<pad>", "<unk>"])
    trainer = CorpusTrainer(config=config)

    vocab, merges, stats = trainer.train_from_file(temp_path)

    assert len(vocab) <= 270
    assert stats["words"] > 0
    assert stats["training_time_seconds"] >= 0
    assert len(merges) > 0
