"""
Document Normalizer (Stage 1) standardizing Unicode, whitespace, and character sets across diverse sources.
"""

import re
import unicodedata
from typing import Optional


class DocumentNormalizer:
    """
    Stage 1: Production Document Normalizer.
    
    Standardizes:
    - Unicode NFKC representation (normalizes composite diacritics and ligatures).
    - Smart / curly quotes to standard ASCII equivalents.
    - Linebreaks (standardizes Windows CRLF to Unix LF).
    - Redundant blank lines (collapses 3+ consecutive newlines to 2).
    - Non-breaking spaces and invisible zero-width spaces.
    """

    # Quote replacement map
    QUOTE_MAP = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "«": '"',
        "»": '"',
        "‹": "'",
        "›": "'",
        "`": "'",
    }

    # Dash replacement map
    DASH_MAP = {
        "—": "-",
        "–": "-",
        "―": "-",
        "…": "...",
    }

    def __init__(
        self,
        normalize_unicode: bool = True,
        normalize_quotes: bool = True,
        normalize_dashes: bool = True,
        strip_control_chars: bool = True,
    ) -> None:
        self.normalize_unicode = normalize_unicode
        self.normalize_quotes = normalize_quotes
        self.normalize_dashes = normalize_dashes
        self.strip_control_chars = strip_control_chars

    def normalize(self, text: str) -> str:
        """
        Normalize raw text document string.
        
        Args:
            text: Raw input text.
            
        Returns:
            Clean normalized text string.
        """
        if not text:
            return ""

        # 1. Unicode NFKC Normalization
        if self.normalize_unicode:
            text = unicodedata.normalize("NFKC", text)

        # 2. Standardize Line Endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Replace non-breaking spaces & zero-width spaces
        text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")

        # 4. Normalize Quotes
        if self.normalize_quotes:
            for fancy, standard in self.QUOTE_MAP.items():
                text = text.replace(fancy, standard)

        # 5. Normalize Dashes & Ellipsis
        if self.normalize_dashes:
            for fancy, standard in self.DASH_MAP.items():
                text = text.replace(fancy, standard)

        # 6. Strip disruptive ASCII control characters (keeping tab and newline)
        if self.strip_control_chars:
            text = "".join(ch for ch in text if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127))

        # 7. Strip Wikipedia wiki-markup boilerplate (e.g. [edit], [àtúnṣe | edit source], [12])
        text = re.sub(r"\[(?:àtúnṣe\s*\|\s*)?edit(?:\s*source)?\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\d+\]", "", text)

        # 8. Collapse excessive consecutive blank lines (max 2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()
