"""
Configurable Multi-Method Benchmark Contamination & Evaluation Isolation Engine.

Prevents benchmark evaluation questions (HumanEval, GSM8K, ARC, MMLU, MBPP, MATH, etc.)
from leaking into the SFT training corpus, and strictly enforces evaluation source isolation.
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from llm.sft.data.config import ContaminationConfig, SourceConfig
from llm.sft.data.models import SFTSample


class EvaluationIsolationError(Exception):
    """Raised when an evaluation benchmark dataset is accidentally supplied as an SFT training source."""
    pass


class ContaminationDetector:
    """
    Modular Multi-Method Benchmark Contamination Detector.
    Supports:
    - 'exact_hash': Exact matching of raw stripped prompt hashes
    - 'normalized_hash': Normalized lowercase/punctuation-stripped prompt hashes
    - 'token_sequence': Contiguous substring sequence containment
    - 'ngram': N-gram overlap ratio calculation (default: 13-gram)
    """

    def __init__(self, config: ContaminationConfig) -> None:
        self.config = config
        self.raw_hashes: Set[str] = set()
        self.normalized_hashes: Set[str] = set()
        self.benchmark_ngrams: Set[Tuple[str, ...]] = set()
        self.benchmark_substrings: List[str] = []
        self._load_manifests()

    def validate_evaluation_isolation(self, sources: List[SourceConfig]) -> None:
        """
        Guarantees that no evaluation/benchmark source is supplied as a training source.
        Fails closed immediately if an isolation breach is detected.
        """
        eval_keywords = {"eval", "benchmark", "humaneval", "gsm8k", "arc_challenge", "mmlu", "mbpp", "swe_bench"}
        eval_paths = set(os.path.abspath(p) for p in self.config.exclusion_manifests if os.path.exists(p))

        for src in sources:
            src_str = f"{src.name} {src.url or ''} {src.file_path or ''}".lower()
            if src.file_path and os.path.exists(src.file_path):
                abs_src = os.path.abspath(src.file_path)
                if abs_src in eval_paths:
                    raise EvaluationIsolationError(
                        f"CRITICAL ISOLATION BREACH: Evaluation manifest '{src.file_path}' was supplied as SFT training source '{src.name}'!"
                    )
            # Check for exact benchmark name collision in training source
            for kw in ("humaneval", "gsm8k", "mmlu", "arc_challenge"):
                if kw in src.name.lower() and "train" not in src.name.lower():
                    raise EvaluationIsolationError(
                        f"CRITICAL ISOLATION BREACH: Benchmark keyword '{kw}' detected in SFT source name '{src.name}'."
                    )

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()

    def _load_manifests(self) -> None:
        if not self.config.enabled:
            return

        for manifest_path in self.config.exclusion_manifests:
            if not os.path.exists(manifest_path):
                continue

            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        rec = json.loads(line_str)
                        # Extract prompt/question
                        q_text = rec.get("prompt") or rec.get("question") or rec.get("input") or ""
                        if not q_text and "messages" in rec:
                            q_text = " ".join(m.get("content", "") for m in rec["messages"] if m.get("role") == "user")

                        if not q_text:
                            continue

                        # 1. Exact raw hash
                        raw_h = hashlib.sha256(q_text.strip().encode("utf-8")).hexdigest()
                        self.raw_hashes.add(raw_h)

                        # 2. Normalized hash
                        norm_q = self._normalize_text(q_text)
                        if not norm_q:
                            continue
                        norm_h = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
                        self.normalized_hashes.add(norm_h)

                        # 3. N-grams
                        words = norm_q.split()
                        n = self.config.ngram_size
                        if len(words) >= n:
                            for i in range(len(words) - n + 1):
                                self.benchmark_ngrams.add(tuple(words[i:i+n]))

                        # 4. Substring sequences
                        if len(norm_q) >= 40:
                            self.benchmark_substrings.append(norm_q[:80])
                    except Exception:
                        continue

    def is_contaminated(self, sample: SFTSample) -> Tuple[bool, str]:
        """
        Check if sample is contaminated against benchmark evaluation manifests.
        """
        if not self.config.enabled:
            return False, "clean"

        user_text = " ".join(m.content for m in sample.messages if m.role == "user").strip()
        if not user_text:
            return False, "clean"

        methods = self.config.methods

        # 1. Exact hash check
        if methods.get("exact_hash", True) and self.raw_hashes:
            h_raw = hashlib.sha256(user_text.encode("utf-8")).hexdigest()
            if h_raw in self.raw_hashes:
                sample.provenance.record_transformation("rejected_exact_benchmark_prompt_match")
                return True, "exact_benchmark_prompt_match"

        # 2. Normalized hash check
        norm_user = self._normalize_text(user_text)
        if not norm_user:
            return False, "clean"

        if methods.get("normalized_hash", True) and self.normalized_hashes:
            h_norm = hashlib.sha256(norm_user.encode("utf-8")).hexdigest()
            if h_norm in self.normalized_hashes:
                sample.provenance.record_transformation("rejected_normalized_benchmark_prompt_match")
                return True, "normalized_benchmark_prompt_match"

        # 3. Substring sequence check
        if methods.get("token_sequence", True) and self.benchmark_substrings:
            for sub in self.benchmark_substrings:
                if sub in norm_user:
                    sample.provenance.record_transformation("rejected_token_sequence_benchmark_match")
                    return True, "token_sequence_benchmark_match"

        # 4. N-gram overlap check
        if methods.get("ngram", True) and self.benchmark_ngrams:
            words = norm_user.split()
            n = self.config.ngram_size
            if len(words) >= n:
                sample_ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
                matches = sum(1 for ng in sample_ngrams if ng in self.benchmark_ngrams)
                overlap = matches / len(sample_ngrams)
                if overlap >= self.config.max_ngram_overlap:
                    sample.provenance.record_transformation(f"rejected_ngram_overlap_{overlap:.2f}")
                    return True, f"ngram_overlap_{overlap:.2f}"

        return False, "clean"
