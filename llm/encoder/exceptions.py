"""
Custom domain exceptions for the Corpus Encoder pipeline.
"""


class CorpusEncoderError(Exception):
    """Base exception for all corpus encoder errors."""
    pass


class CorpusNotFoundError(CorpusEncoderError):
    """Raised when the specified text corpus file cannot be found."""
    pass


class TokenizerNotFoundError(CorpusEncoderError):
    """Raised when the tokenizer model directory or artifacts cannot be found."""
    pass


class InvalidSplitError(CorpusEncoderError):
    """Raised when the train/validation split percentage is out of range (0.0 < split < 1.0)."""
    pass


class InvalidOutputDirectoryError(CorpusEncoderError):
    """Raised when the output directory is invalid or non-writable."""
    pass
