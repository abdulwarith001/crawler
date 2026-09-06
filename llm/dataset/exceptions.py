"""
Custom domain exceptions for the GPT Dataset Engine.
"""


class DatasetError(Exception):
    """Base exception for all dataset builder errors."""
    pass


class DatasetFileNotFoundError(DatasetError):
    """Raised when a binary dataset file (train.bin or validation.bin) cannot be found."""
    pass


class MetadataInvalidError(DatasetError):
    """Raised when metadata.json is missing, unreadable, or invalid."""
    pass


class ContextLengthError(DatasetError):
    """Raised when context_length or stride configuration is invalid."""
    pass


class DatasetMismatchError(DatasetError):
    """Raised when the binary file size does not match metadata token counts/dtypes."""
    pass


class DomainExhaustionError(DatasetError):
    """Raised when a data domain stream is exhausted prematurely while allow_replay=False."""
    pass
