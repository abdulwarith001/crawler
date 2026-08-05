"""
Domain exception hierarchy for the GPT DataLoader Engine.
"""


class DataLoaderError(Exception):
    """Base exception for all DataLoader errors."""
    pass


class InvalidConfigError(DataLoaderError):
    """Raised when TrainingConfig attributes are invalid."""
    pass


class DeviceNotSupportedError(DataLoaderError):
    """Raised when an unsupported target device is requested."""
    pass


class BatchError(DataLoaderError):
    """Raised when batch tensor operations or shapes fail."""
    pass
