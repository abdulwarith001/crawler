"""
Text Normalization module for Tokenizer Pipeline.
"""

import re
import unicodedata
from typing import Dict, Optional
from .config import NormalizerConfig


class TextNormalizer:
    """
    Reusable text normalizer for pre-processing corpus and inference text.
    
    Handles Unicode canonical normalization, quote standardization, punctuation cleaning,
    casing, and whitespace normalization while preserving leading code indentation.
    """

    # Quote replacement table
    QUOTE_TRANSLATION: Dict[int, str] = str.maketrans({
        '“': '"', '”': '"', '„': '"', '‟': '"', '«': '"', '»': '"',
        '‘': "'", '’': "'", '‛': "'", '`': "'", '´': "'"
    })

    # Punctuation replacement table
    PUNCT_TRANSLATION: Dict[int, str] = str.maketrans({
        '—': '-', '–': '-', '−': '-', '―': '-',
        '…': '...',
    })

    # Regex for collapsing multiple non-newline spaces/tabs
    _INTERNAL_SPACES_RE = re.compile(r'[ \t]{2,}')

    def __init__(self, config: Optional[NormalizerConfig] = None) -> None:
        """
        Initialize TextNormalizer with specified configuration.
        
        Args:
            config: Configuration options for normalization. If None, default config is used.
        """
        self.config = config or NormalizerConfig()

    def normalize(self, text: str) -> str:
        """
        Apply the normalization pipeline to the input text.
        
        Args:
            text: Raw input string.
            
        Returns:
            Normalized string.
        """
        if not text:
            return ""

        # 1. Unicode Normalization
        if self.config.unicode_normal_form:
            text = unicodedata.normalize(self.config.unicode_normal_form, text)

        # 2. Quote Normalization
        if self.config.normalize_quotes:
            text = text.translate(self.QUOTE_TRANSLATION)

        # 3. Punctuation Normalization
        if self.config.normalize_punctuation:
            text = text.translate(self.PUNCT_TRANSLATION)

        # 4. Lowercasing (if configured)
        if self.config.lowercase:
            text = text.lower()

        # 5. Whitespace Normalization
        if self.config.normalize_whitespace:
            text = self._normalize_whitespace(text)

        return text

    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize internal spaces and tabs while optionally preserving code indentation.
        """
        if not self.config.preserve_indentation:
            # Collapse all space/tab runs across whole text
            lines = text.splitlines(keepends=True)
            normalized_lines = []
            for line in lines:
                has_newline = line.endswith('\n') or line.endswith('\r')
                content = line.rstrip('\r\n')
                cleaned = self._INTERNAL_SPACES_RE.sub(' ', content.strip())
                if cleaned or has_newline:
                    normalized_lines.append(cleaned + ('\n' if has_newline else ''))
            return "".join(normalized_lines)

        # Preserve indentation per line
        lines = text.splitlines(keepends=True)
        normalized_lines = []

        for line in lines:
            # Separate newline ending
            ending = ""
            if line.endswith("\r\n"):
                ending = "\n"
                core = line[:-2]
            elif line.endswith("\n") or line.endswith("\r"):
                ending = "\n"
                core = line[:-1]
            else:
                core = line

            if not core:
                normalized_lines.append(ending)
                continue

            # Extract leading whitespace (indentation)
            leading_len = len(core) - len(core.lstrip(' \t'))
            leading_whitespace = core[:leading_len]
            content = core[leading_len:]

            # Collapse internal duplicate spaces/tabs in line content
            content_cleaned = self._INTERNAL_SPACES_RE.sub(' ', content).rstrip(' \t')

            normalized_lines.append(leading_whitespace + content_cleaned + ending)

        return "".join(normalized_lines)
