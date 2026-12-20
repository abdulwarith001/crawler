"""
Domain Quality Filters (Stage 2) evaluating syntax, math formulas, and text quality heuristics.
"""

import ast
import re
from typing import Any, Dict, Optional, Tuple


class CodeQualityFilter:
    """
    Quality and syntax validator for code documents.
    """

    def __init__(
        self,
        ast_check: bool = True,
        min_lines: int = 5,
        max_line_length: int = 1000,
        strip_minified: bool = True,
    ) -> None:
        self.ast_check = ast_check
        self.min_lines = min_lines
        self.max_line_length = max_line_length
        self.strip_minified = strip_minified

    def filter(self, code: str, language: str = "python") -> Tuple[bool, Optional[str]]:
        """
        Evaluate code snippet quality.
        
        Returns:
            (passes_bool, failure_reason_or_None)
        """
        lines = code.splitlines()
        if len(lines) < self.min_lines:
            return False, f"Too short: {len(lines)} lines < {self.min_lines}"

        # Check for minified one-liners
        if self.strip_minified:
            avg_line_len = len(code) / max(1, len(lines))
            if avg_line_len > 250:
                return False, f"Suspected minified file (avg line len {avg_line_len:.1f} > 250)"

        # Check max single line length
        for i, l in enumerate(lines[:50]):
            if len(l) > self.max_line_length:
                return False, f"Line {i+1} exceeds max length ({len(l)} > {self.max_line_length})"

        # Reject bulk SQL INSERT dumps and raw numeric CSV/TSV data tables
        sample_lines = [l.strip() for l in lines[:50] if l.strip()]
        if len(sample_lines) >= 5:
            sql_dump_hits = sum(
                1 for l in sample_lines
                if l.upper().startswith("INSERT INTO ") or l.upper().startswith("VALUES (") or l.upper().startswith("VALUES(")
            )
            if sql_dump_hits / len(sample_lines) >= 0.40:
                return False, f"Suspected bulk SQL INSERT data dump ({sql_dump_hits}/{len(sample_lines)} lines)"

            tabular_hits = 0
            for l in sample_lines:
                delim = "\t" if l.count("\t") >= 3 else ("," if l.count(",") >= 3 else None)
                if delim:
                    cells = [c.strip() for c in l.split(delim) if c.strip()]
                    num_cells = sum(1 for c in cells if re.match(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$", c))
                    if len(cells) >= 4 and (num_cells / len(cells)) >= 0.50:
                        tabular_hits += 1
            if tabular_hits / len(sample_lines) >= 0.50:
                return False, f"Suspected raw numeric CSV/TSV data table ({tabular_hits}/{len(sample_lines)} lines)"

        # Python AST syntax validation
        if language.lower() in ("python", "py") and self.ast_check:
            try:
                ast.parse(code)
            except SyntaxError as e:
                return False, f"SyntaxError: {e.msg} at line {e.lineno}"
            except (RecursionError, ValueError, MemoryError) as e:
                return False, f"AST Parse Error ({type(e).__name__}): {e}"
            except Exception as e:
                return False, f"AST Parse Exception: {e}"

        return True, None


class MathQualityFilter:
    """
    Filter verifying LaTeX mathematical formula density and equation preservation.
    """

    LATEX_PATTERNS = [
        r"\$.*?\$",
        r"\\\[.*?\\\]",
        r"\\\(.*?\\\)",
        r"\\begin\{(?:equation|align|gather|matrix|pmatrix)\}",
        r"\\frac\{.*?\}\{.*?\}",
        r"\\sqrt\{.*?\}",
        r"\\sum_\{.*?\}",
        r"\\int_\{.*?\}",
    ]

    def __init__(self, min_math_density: float = 0.01, min_length: int = 50) -> None:
        self.min_math_density = min_math_density
        self.min_length = min_length
        self.compiled_patterns = [re.compile(p, re.DOTALL) for p in self.LATEX_PATTERNS]

    def filter(self, text: str) -> Tuple[bool, Optional[str]]:
        if len(text) < self.min_length:
            return False, f"Text length {len(text)} < {self.min_length}"

        # Calculate character count inside math environments
        math_chars = 0
        for pattern in self.compiled_patterns:
            for match in pattern.finditer(text):
                math_chars += len(match.group(0))

        density = math_chars / max(1, len(text))
        if density < self.min_math_density:
            return False, f"Math density {density:.4f} < {self.min_math_density}"

        return True, None


class TextQualityFilter:
    """
    Heuristic quality filter for general educational and natural language text.
    """

    def __init__(
        self,
        min_words: int = 5,
        max_repetition_ratio: float = 0.25,
        min_alphanumeric_ratio: float = 0.60,
    ) -> None:
        self.min_words = min_words
        self.max_repetition_ratio = max_repetition_ratio
        self.min_alphanumeric_ratio = min_alphanumeric_ratio

    def filter(self, text: str) -> Tuple[bool, Optional[str]]:
        words = text.split()
        if len(words) < self.min_words:
            return False, f"Word count {len(words)} < {self.min_words}"

        # Alphanumeric character ratio
        alnum_chars = sum(1 for ch in text if ch.isalnum() or ch.isspace())
        alnum_ratio = alnum_chars / max(1, len(text))
        if alnum_ratio < self.min_alphanumeric_ratio:
            return False, f"Low alphanumeric ratio: {alnum_ratio:.2f} < {self.min_alphanumeric_ratio}"

        # Repetition check (repeated n-grams)
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if lines:
            unique_lines = len(set(lines))
            dup_line_ratio = 1.0 - (unique_lines / len(lines))
            if dup_line_ratio > self.max_repetition_ratio:
                return False, f"High duplicate line ratio: {dup_line_ratio:.2f} > {self.max_repetition_ratio}"

        return True, None


class CompositeQualityFilter:
    """
    Dispatcher routing documents to domain-specific quality filters.
    """

    def __init__(self) -> None:
        self.code_filter = CodeQualityFilter()
        self.math_filter = MathQualityFilter()
        self.text_filter = TextQualityFilter()

    def filter_document(
        self,
        text: str,
        domain: str = "text",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        metadata = metadata or {}
        dom = domain.lower()

        try:
            if dom in ("code", "code_anchor"):
                lang = (
                    metadata.get("language")
                    or metadata.get("lang")
                    or metadata.get("subset")
                    or metadata.get("file_name", "").split(".")[-1]
                    or "unknown"
                )
                return self.code_filter.filter(text, language=lang)
            elif dom == "math":
                return self.math_filter.filter(text)
            else:
                return self.text_filter.filter(text)
        except Exception as e:
            return False, f"Filter exception ({type(e).__name__}): {e}"


# Backward compatibility alias
QualityFilterEngine = CompositeQualityFilter

