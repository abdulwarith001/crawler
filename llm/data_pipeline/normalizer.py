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

    # Quote replacement map (curly/fancy quotes only; preserve backticks for code and markdown)
    QUOTE_MAP = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "«": '"',
        "»": '"',
        "‹": "'",
        "›": "'",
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
        unicode_form: Optional[str] = "NFKC",
        normalize_quotes: bool = True,
        normalize_dashes: bool = True,
        strip_control_chars: bool = True,
        strip_wiki_boilerplate: bool = False,
    ) -> None:
        self.normalize_unicode = normalize_unicode
        self.unicode_form = unicode_form if normalize_unicode else None
        self.normalize_quotes = normalize_quotes
        self.normalize_dashes = normalize_dashes
        self.strip_control_chars = strip_control_chars
        self.strip_wiki_boilerplate = strip_wiki_boilerplate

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

        # 1. Unicode Normalization (NFC / NFKC)
        if self.normalize_unicode and self.unicode_form:
            text = unicodedata.normalize(self.unicode_form, text)

        # 2. Standardize Line Endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Replace non-breaking spaces, zero-width spaces & leaked third-party EOT tokens
        text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
        text = text.replace("<|endoftext|>", "").replace("<|eot_id|>", "")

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

        # 7. Strip Wikipedia wiki-markup boilerplate (only if enabled, never on code/JSON/math)
        if self.strip_wiki_boilerplate:
            text = re.sub(r"\[(?:àtúnṣe\s*\|\s*)?edit(?:\s*source)?\]", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\[\d+\]", "", text)

        # 8. Collapse excessive consecutive blank lines (max 2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

