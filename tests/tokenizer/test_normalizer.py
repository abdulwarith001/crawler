"""
Unit tests for TextNormalizer.
"""

import pytest
from llm.tokenizer.config import NormalizerConfig
from llm.tokenizer.normalizer import TextNormalizer


def test_unicode_normalization():
    # Combining characters: 'e' + combining acute accent -> single canonical character 'é'
    config = NormalizerConfig(unicode_normal_form="NFKC")
    normalizer = TextNormalizer(config)
    
    decomposed = "e\u0301"  # e + acute accent
    normalized = normalizer.normalize(decomposed)
    assert normalized == "é"
    assert len(normalized) == 1


def test_quote_normalization():
    config = NormalizerConfig(normalize_quotes=True)
    normalizer = TextNormalizer(config)

    smart_text = "“Hello world,” said ‘Alice’."
    normalized = normalizer.normalize(smart_text)
    assert normalized == '"Hello world," said \'Alice\'.'


def test_punctuation_normalization():
    config = NormalizerConfig(normalize_punctuation=True)
    normalizer = TextNormalizer(config)

    text = "Wait—what… really–no?"
    normalized = normalizer.normalize(text)
    assert normalized == "Wait-what... really-no?"


def test_lowercase():
    config = NormalizerConfig(lowercase=True)
    normalizer = TextNormalizer(config)

    text = "PyThOn 3.12 Tokenizer Engine!"
    normalized = normalizer.normalize(text)
    assert normalized == "python 3.12 tokenizer engine!"


def test_whitespace_and_indentation_preservation():
    config = NormalizerConfig(normalize_whitespace=True, preserve_indentation=True)
    normalizer = TextNormalizer(config)

    code_snippet = (
        "def foo():\n"
        "    x  =   10  +  20\n"
        "        y =  'bar'   \n"
    )

    normalized = normalizer.normalize(code_snippet)
    expected = (
        "def foo():\n"
        "    x = 10 + 20\n"
        "        y = 'bar'\n"
    )
    assert normalized == expected


def test_empty_string():
    normalizer = TextNormalizer()
    assert normalizer.normalize("") == ""
