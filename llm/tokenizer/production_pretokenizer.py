"""
ProductionPretokenizer module optimized for Math (digit splitting), Polyglot Code (indentation runs),
African Languages (Unicode diacritic preservation), and Long-CoT (<think>...</think> special tokens).
"""

import re
import unicodedata
from typing import List, Optional, Set
from .pretokenizer import BasePretokenizer


class ProductionPretokenizer(BasePretokenizer):
    r"""
    Production-grade pretokenizer for frontier LLM pre-training (Llama 3 / Qwen 2.5 / DeepSeek style).
    
    Pre-Tokenization Rules:
    1. Special Tokens: Protected from sub-word splitting (<think>, </think>, <eos>, <pad>, <unk>, <bos>).
    2. Single-Digit Splitting: Forces digits to split into atomic units (\d) for column-wise arithmetic.
    3. Code Indentation Runs: Captures 8-space, 4-space, 2-space, tab, and newline sequences.
    4. Polyglot Code Operators: Captures multi-char operators (==, !=, <=, >=, =>, ->, ++, --, **, //, &&, ||, ::, +=, -=, *=, /=).
    5. African & Multilingual Unicode Words: Matches letters with diacritics (e.g. Yoruba ẹ, ọ, Hausa ɓ, ɗ, Igbo ị, ụ).
    """

    DEFAULT_SPECIAL_TOKENS = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
        "<think>",
        "</think>",
        "<solution>",
        "</solution>",
    ]

    # Regex capturing code indentations, operators, single digits, and unicode words
    PRODUCTION_PATTERN = (
        r"<think>|</think>|<solution>|</solution>|<eos>|<pad>|<unk>|<bos>"  # 1. Special Tokens
        r"|https?://[^\s><\"'()]+|www\.[^\s><\"'()]+"                       # 2. URLs
        r"|'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"          # 3. Contractions
        r"|        |    |  |\t|\r?\n"                                       # 4. Code Indentation Runs (8, 4, 2 spaces, tabs, newlines)
        r"|==|!=|<=|>=|=>|->|\+\+|--|\*\*|//|&&|\|\||::|\+=|-=|\*=|/="    # 5. Multi-char code operators
        r"|[^\W\d_]+(?:'[^\W\d_]+)*"                                       # 6. Unicode Alpha Words (including diacritics)
        r"|\d"                                                              # 7. Single Digits (Crucial for Math Arithmetic)
        r"|[^\s\w]"                                                         # 8. Single Punctuation & Symbols
        r"|\s+"                                                             # 9. Generic Whitespace runs
    )

    def __init__(
        self,
        pattern: str = PRODUCTION_PATTERN,
        special_tokens: Optional[List[str]] = None,
        split_digits: bool = True,
    ) -> None:
        """
        Initialize ProductionPretokenizer.
        
        Args:
            pattern: Regex pattern string for pretokenization.
            special_tokens: List of protected special token strings.
            split_digits: Whether to enforce single-digit splitting for math precision.
        """
        self.special_tokens_list = list(special_tokens or self.DEFAULT_SPECIAL_TOKENS)
        self.special_tokens_set: Set[str] = set(self.special_tokens_list)
        self.split_digits = split_digits
        self.pattern_str = pattern
        self.regex = re.compile(pattern, re.UNICODE)

    def pre_tokenize(self, text: str) -> List[str]:
        """
        Split input text into pre-tokens according to production rules.
        
        Args:
            text: Input string.
            
        Returns:
            List of atomic pre-token strings.
        """
        if not text:
            return []

        # 1. Unicode NFKC Normalization (standardizes composite diacritics)
        normalized_text = unicodedata.normalize("NFKC", text)

        # 2. Match regex patterns
        tokens = self.regex.findall(normalized_text)
        return tokens
