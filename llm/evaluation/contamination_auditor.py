"""
ContaminationAuditor: N-Gram and Exact Match Contamination Auditing.

Checks benchmark question banks against pretraining corpus documents for 13-gram
and normalized string overlaps.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class ContaminationMatch:
    benchmark_name: str
    example_id: str
    matched_ngram: str
    corpus_document_id: str
    source: str


class ContaminationAuditor:
    """
    Scans pretraining corpus for academic benchmark overlap.
    """

    def __init__(self, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size

    @staticmethod
    def normalize_text(text: str) -> str:
        """Lowercases, strips punctuation, and normalizes whitespace."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    def extract_ngrams(self, text: str) -> Set[str]:
        """Extract set of N-word shingles from normalized text."""
        words = self.normalize_text(text).split()
        if len(words) < self.ngram_size:
            return set([" ".join(words)]) if words else set()
        ngrams = set()
        for i in range(len(words) - self.ngram_size + 1):
            ngrams.add(" ".join(words[i : i + self.ngram_size]))
        return ngrams

    def audit_benchmarks_against_corpus(
        self,
        benchmark_examples: List[Dict[str, Any]],  # List of {"id": ..., "benchmark": ..., "text": ...}
        corpus_jsonl_paths: List[str],
        max_corpus_lines_per_file: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Builds inverted index of benchmark N-grams and streams corpus documents to detect overlap.
        """
        start_time = time.time()

        # Step 1: Index benchmark N-grams
        ngram_to_bench_id: Dict[str, List[Tuple[str, str]]] = {}
        total_benchmark_ngrams = 0

        for item in benchmark_examples:
            b_name = item.get("benchmark", "unknown")
            ex_id = item.get("id", "ex")
            text = item.get("text", item.get("prompt", ""))
            ngrams = self.extract_ngrams(text)
            for ng in ngrams:
                if ng not in ngram_to_bench_id:
                    ngram_to_bench_id[ng] = []
                ngram_to_bench_id[ng].append((b_name, ex_id))
                total_benchmark_ngrams += 1

        # Step 2: Stream corpus lines and test for N-gram membership
        matches: List[Dict[str, Any]] = []
        contaminated_examples: Set[str] = set()
        total_corpus_docs_scanned = 0

        for c_path in corpus_jsonl_paths:
            if not os.path.exists(c_path):
                continue

            source_name = os.path.basename(c_path).replace(".jsonl", "")
            with open(c_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    if max_corpus_lines_per_file and line_idx >= max_corpus_lines_per_file:
                        break

                    trimmed = line.strip()
                    if not trimmed:
                        continue
                    total_corpus_docs_scanned += 1

                    try:
                        doc = json.loads(trimmed)
                        doc_text = doc.get("text", "")
                        doc_id = doc.get("id", f"{source_name}_{line_idx}")
                    except Exception:
                        doc_text = trimmed
                        doc_id = f"{source_name}_{line_idx}"

                    doc_ngrams = self.extract_ngrams(doc_text)
                    for d_ng in doc_ngrams:
                        if d_ng in ngram_to_bench_id:
                            for b_name, ex_id in ngram_to_bench_id[d_ng]:
                                contaminated_examples.add(f"{b_name}:{ex_id}")
                                if len(matches) < 200:  # Cap stored matches
                                    matches.append({
                                        "benchmark": b_name,
                                        "example_id": ex_id,
                                        "matched_ngram": d_ng,
                                        "corpus_source": source_name,
                                        "corpus_doc_id": doc_id,
                                    })

        elapsed = max(0.001, time.time() - start_time)
        contamination_rate = len(contaminated_examples) / max(1, len(benchmark_examples))

        return {
            "audited_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "ngram_size": self.ngram_size,
            "total_benchmark_examples_audited": len(benchmark_examples),
            "total_unique_benchmark_ngrams": len(ngram_to_bench_id),
            "total_corpus_documents_scanned": total_corpus_docs_scanned,
            "total_contaminated_examples": len(contaminated_examples),
            "contamination_rate_pct": round(contamination_rate * 100, 4),
            "elapsed_seconds": round(elapsed, 2),
            "sample_matches": matches[:50],
        }
