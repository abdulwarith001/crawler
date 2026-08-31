"""
Benchmark Decontaminator (Stage 5) preventing test-set contamination across HumanEval, MBPP, and GSM8K.
"""

import re
from typing import Dict, List, Optional, Set, Tuple


class BenchmarkDecontaminator:
    """
    Stage 5: 13-gram Benchmark Contamination Detector.
    
    Extracts n-grams from benchmark test prompts and scans pre-training documents
    to ensure zero benchmark leakage before training starts.
    """

    def __init__(
        self,
        n_gram_size: int = 13,
        benchmark_samples: Optional[List[str]] = None,
    ) -> None:
        self.n_gram_size = n_gram_size
        self.benchmark_ngrams: Set[str] = set()
        self.total_scanned: int = 0
        self.contaminated_docs: int = 0

        # Load reference benchmark n-grams if provided
        if benchmark_samples:
            for sample in benchmark_samples:
                self.add_benchmark_text(sample)

    def _extract_ngrams(self, text: str) -> Set[str]:
        words = re.findall(r"\w+", text.lower())
        if len(words) < self.n_gram_size:
            return set()
        ngrams = set()
        for i in range(len(words) - self.n_gram_size + 1):
            ngram = " ".join(words[i : i + self.n_gram_size])
            ngrams.add(ngram)
        return ngrams

    def add_benchmark_text(self, text: str) -> None:
        """Register benchmark test prompt n-grams into the contamination index."""
        ngrams = self._extract_ngrams(text)
        self.benchmark_ngrams.update(ngrams)

    def is_contaminated(self, document_text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if document contains any 13-gram overlap with benchmark test suites.
        
        Returns:
            (is_contaminated_bool, matched_ngram_or_None)
        """
        self.total_scanned += 1
        doc_ngrams = self._extract_ngrams(document_text)

        intersection = doc_ngrams.intersection(self.benchmark_ngrams)
        if intersection:
            self.contaminated_docs += 1
            matched = next(iter(intersection))
            return True, f"CONTAMINATED (matched 13-gram: '{matched}')"

        return False, None

    @property
    def statistics(self) -> Dict[str, int]:
        return {
            "total_documents_scanned": self.total_scanned,
            "contaminated_documents_removed": self.contaminated_docs,
            "indexed_benchmark_ngrams": len(self.benchmark_ngrams),
        }
