"""
Pretokenization module for breaking text into atomic pre-tokens.
"""

import re
from abc import ABC, abstractmethod
from typing import List, Pattern


class BasePretokenizer(ABC):
    """
    Abstract base class for all Pretokenizers.
    Allows easy pluggability of custom regex or rule-based pretokenization strategies.
    """

    @abstractmethod
    def pre_tokenize(self, text: str) -> List[str]:
        """
        Split normalized text into a list of initial atomic pre-token strings.
        
        Args:
            text: Normalized input text.
            
        Returns:
            List of pre-token strings preserving all original characters.
        """
        pass


class RegexPretokenizer(BasePretokenizer):
    """
    Production-grade regex-based pretokenizer.
    
    Splits text into atomic units covering:
    - Web URLs (e.g., https://example.com)
    - Contractions (e.g., don't, I'm, system's)
    - Words / Alpha sequences
    - Numbers (integers and decimals, e.g., 42, 3.14)
    - Multi-character code operators (e.g., ==, !=, <=, >=, =>, ->, ++, --, &&, ||)
    - Brackets and individual punctuation symbols
    - Whitespace sequences (spaces, tabs, newlines)
    """

    # Comprehensive master pretokenization regex pattern
    DEFAULT_PATTERN = (
        r'https?://[^\s><"\'()]+|www\.[^\s><"\'()]+'                 # 1. URLs
        r"|'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"    # 2. English contractions
        r"|[a-zA-Z_][a-zA-Z0-9_]*"                                  # 3. Identifiers / Words
        r"|\d+(?:\.\d+)?"                                           # 4. Numbers (int/float)
        r"|==|!=|<=|>=|=>|->|\+\+|--|\*\*|//|&&|\|\|"               # 5. Multi-char operators
        r"|\s+"                                                     # 6. Whitespace runs (including newlines)
        r"|[^\s\w]"                                                 # 7. Any remaining single punctuation / symbol
    )

    def __init__(self, pattern: str = DEFAULT_PATTERN) -> None:
        """
        Initialize RegexPretokenizer with a regex pattern.
        
        Args:
            pattern: Raw regex pattern used for token splitting.
        """
        self.pattern_str = pattern
        self.compiled_pattern: Pattern[str] = re.compile(pattern)

    def pre_tokenize(self, text: str) -> List[str]:
        """
        Splits input text using the compiled regex pattern.
        Ensures zero information loss (all characters in text are preserved).
        """
        if not text:
            return []

        tokens: List[str] = []
        last_idx = 0

        for match in self.compiled_pattern.finditer(text):
            start, end = match.span()
            # If there was an unmatched gap before this match, capture it
            if start > last_idx:
                tokens.append(text[last_idx:start])
            tokens.append(match.group(0))
            last_idx = end

        # Capture any remaining unmatched trailing substring
        if last_idx < len(text):
            tokens.append(text[last_idx:])

        return tokens
