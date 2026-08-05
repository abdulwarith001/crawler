"""
Unit tests for DocumentEncoder module.
"""

import os
import pytest
from llm.encoder.corpus_reader import Document
from llm.encoder.document_encoder import DocumentEncoder
from llm.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def loaded_tokenizer():
    model_dir = "models/tokenizer"
    if not os.path.exists(model_dir):
        pytest.skip("Trained tokenizer model not found in models/tokenizer")
    return Tokenizer.load(model_dir)


def test_document_encoding_with_eos(loaded_tokenizer):
    encoder = DocumentEncoder(loaded_tokenizer, append_eos=True)
    doc = Document(line_number=1, text="def current_user(): return NextAuth()")

    token_ids = encoder.encode_document(doc)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    # Verify EOS token ID (3) is appended at the end
    eos_id = loaded_tokenizer.vocab.get_id(b"<eos>")
    assert token_ids[-1] == eos_id


def test_document_encoding_without_eos(loaded_tokenizer):
    encoder = DocumentEncoder(loaded_tokenizer, append_eos=False)
    doc = Document(line_number=1, text="const [state, setState] = useState(null);")

    token_ids = encoder.encode_document(doc)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    eos_id = loaded_tokenizer.vocab.get_id(b"<eos>")
    assert token_ids[-1] != eos_id


def test_empty_document_encoding(loaded_tokenizer):
    encoder = DocumentEncoder(loaded_tokenizer, append_eos=True)
    empty_doc = Document(line_number=5, text="")

    assert encoder.encode_document(empty_doc) == []
