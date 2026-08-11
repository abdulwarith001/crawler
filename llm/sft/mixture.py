"""
SFT Data Mixture and Deduplication Module.

Implements:
- Level 1: SHA-256 Exact Content Deduplication
- Level 2: MinHash / LSH Near-Duplicate Detection
- Mixture Ratio Configurator & Token Counter
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple


class Deduplicator:
    """
    Two-level deduplication engine:
    - Level 1: Exact SHA-256 hash matching over user+assistant content.
    - Level 2: Lightweight 3-gram MinHash Jaccard similarity.
    """

    def __init__(self, near_dup_threshold: float = 0.85, num_hashes: int = 16) -> None:
        self.threshold = near_dup_threshold
        self.num_hashes = num_hashes
        self.exact_hashes: Set[str] = set()
        self.minhash_signatures: List[List[int]] = []
        self.exact_duplicates_removed = 0
        self.near_duplicates_removed = 0

    @staticmethod
    def _extract_content_key(messages: List[Dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "").strip()
            parts.append(f"{role}:{content}")
        return "\n".join(parts)

    def is_exact_duplicate(self, messages: List[Dict[str, str]]) -> bool:
        key = self._extract_content_key(messages)
        sha = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if sha in self.exact_hashes:
            self.exact_duplicates_removed += 1
            return True
        self.exact_hashes.add(sha)
        return False

    @staticmethod
    def _get_shingles(text: str, k: int = 3) -> Set[str]:
        words = re.findall(r"\w+", text.lower())
        if len(words) < k:
            return set(words)
        return set(" ".join(words[i:i+k]) for i in range(len(words) - k + 1))

    def _compute_minhash_signature(self, shingles: Set[str]) -> List[int]:
        sig = []
        for i in range(self.num_hashes):
            min_h = float("inf")
            for shingle in shingles:
                h = int(hashlib.md5(f"{i}:{shingle}".encode("utf-8")).hexdigest(), 16)
                if h < min_h:
                    min_h = h
            sig.append(int(min_h))
        return sig

    def is_near_duplicate(self, messages: List[Dict[str, str]]) -> bool:
        content_text = " ".join([m.get("content", "") for m in messages if m.get("role") in ("user", "assistant")])
        shingles = self._get_shingles(content_text)
        if not shingles:
            return False

        sig = self._compute_minhash_signature(shingles)

        for existing_sig in self.minhash_signatures:
            matches = sum(1 for a, b in zip(sig, existing_sig) if a == b)
            similarity = matches / float(self.num_hashes)
            if similarity >= self.threshold:
                self.near_duplicates_removed += 1
                return True

        self.minhash_signatures.append(sig)
        return False


class MixtureConfig:
    """
    Configurable dataset mixture ratio manager.
    Default Ratios:
    - UltraChat: 20%
    - SlimOrca: 20%
    - CodeFeedback: 25%
    - OASST: 15%
    - MetaMath: 10%
    - Technical/Other: 10%
    """

    def __init__(
        self,
        target_tokens: int = 20_000_000,
        ultrachat_ratio: float = 0.20,
        slimorca_ratio: float = 0.20,
        codefeedback_ratio: float = 0.25,
        oasst_ratio: float = 0.15,
        metamath_ratio: float = 0.10,
        technical_ratio: float = 0.10,
    ) -> None:
        self.target_tokens = target_tokens
        self.ratios = {
            "ultrachat": ultrachat_ratio,
            "slimorca": slimorca_ratio,
            "codefeedback": codefeedback_ratio,
            "oasst": oasst_ratio,
            "metamath": metamath_ratio,
            "technical": technical_ratio,
        }

        total_r = sum(self.ratios.values())
        if abs(total_r - 1.0) > 1e-4:
            # Normalize ratios to sum to 1.0
            for k in self.ratios:
                self.ratios[k] /= total_r

    def get_target_tokens_for_source(self, source: str) -> int:
        ratio = self.ratios.get(source, 0.0)
        return int(self.target_tokens * ratio)
