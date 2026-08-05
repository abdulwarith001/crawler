"""
Streaming Corpus Reader module for line-by-line file reading.
"""

import os
from dataclasses import dataclass
from typing import Generator, Optional
from .exceptions import CorpusNotFoundError


@dataclass(frozen=True)
class Document:
    """
    Represents a single document/line emitted by the CorpusReader.
    
    Attributes:
        line_number: 1-based line number in the source corpus file.
        text: Raw text content of the document.
    """
    line_number: int
    text: str


class CorpusReader:
    """
    Streaming text corpus reader.
    
    Reads UTF-8 encoded text files line-by-line using Python generator expressions.
    Guarantees constant memory consumption (O(1)) regardless of whether the corpus file
    is 10 MB or 500 GB.
    """

    def __init__(self, corpus_path: str, encoding: str = "utf-8", errors: str = "replace") -> None:
        """
        Initialize CorpusReader with file path.
        
        Args:
            corpus_path: Absolute or relative path to the corpus text file.
            encoding: Text encoding (default: 'utf-8').
            errors: Error handling strategy for malformed byte sequences (default: 'replace').
        """
        self.corpus_path = corpus_path
        self.encoding = encoding
        self.errors = errors

        if not os.path.exists(self.corpus_path):
            raise CorpusNotFoundError(f"Corpus file not found: '{self.corpus_path}'")

    def __iter__(self) -> Generator[Document, None, None]:
        """
        Iterate over the corpus file line-by-line, yielding Document objects.
        Filters out blank or whitespace-only lines.
        
        Yields:
            Document instance containing line_number and stripped text.
        """
        line_number = 0
        with open(self.corpus_path, "r", encoding=self.encoding, errors=self.errors) as f:
            for line in f:
                line_number += 1
                stripped = line.strip()
                if stripped:
                    yield Document(line_number=line_number, text=stripped)

    def get_file_size_bytes(self) -> int:
        """Return the size of the corpus file in bytes."""
        return os.path.getsize(self.corpus_path)
