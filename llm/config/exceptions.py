"""
Domain exception hierarchy for the GPT Model Configuration System.
"""


class ConfigError(Exception):
    """Base exception for all configuration errors."""
    pass


class InvalidModelConfigError(ConfigError):
    """Raised when ModelConfig parameters are invalid or incompatible."""
    pass


class ValidationConfigError(ConfigError):
    """Raised when configuration validation checks fail."""
    pass


class SerializationError(ConfigError):
    """Raised when configuration saving or loading fails."""
    pass
