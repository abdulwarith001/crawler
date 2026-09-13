"""
Unit tests for CorpusReader streaming module.
"""

import os
import tempfile
import pytest
from llm.encoder.corpus_reader import CorpusReader, Document
from llm.encoder.exceptions import CorpusNotFoundError


def test_corpus_reader_streaming_and_line_numbers():
    content = (
        "First document content line.\n"
        "\n"  # Blank line to be skipped
        "    \n"  # Whitespace-only line to be skipped
        "Second valid document.\n"
        "Third document line.\n"
    )

    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        reader = CorpusReader(tmp_path)
        documents = list(reader)

        assert len(documents) == 3
        
        assert documents[0] == Document(line_number=1, text="First document content line.")
        assert documents[1] == Document(line_number=4, text="Second valid document.")
        assert documents[2] == Document(line_number=5, text="Third document line.")
    finally:
        os.unlink(tmp_path)


def test_corpus_reader_file_not_found():
    with pytest.raises(CorpusNotFoundError):
        CorpusReader("non_existent_file_xyz_123.txt")


def test_corpus_reader_malformed_utf8():
    # Write invalid UTF-8 bytes to file
    with tempfile.NamedTemporaryFile("wb", delete=False) as tmp:
        tmp.write(b"Valid UTF-8 line\n\x80\xff Invalid bytes\nLast line\n")
        tmp_path = tmp.name

    try:
        reader = CorpusReader(tmp_path, errors="replace")
        documents = list(reader)
        assert len(documents) == 3
        assert "Valid UTF-8 line" in documents[0].text
        assert "Invalid bytes" in documents[1].text
    finally:
        os.unlink(tmp_path)
