"""
Deduplicator (Stages 3 & 4) supporting Exact SHA-256 Hashing and MinHash LSH Near-Deduplication.
"""

import hashlib
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


class MinHash:
    """
    MinHash signature generator for Jaccard similarity estimation.
    """

    def __init__(self, num_perm: int = 64, seed: int = 42) -> None:
        self.num_perm = num_perm
        self.seed = seed
        rng = np.random.RandomState(seed)
        # Generate random linear hash coefficients (a * x + b) mod p
        self.max_val = (1 << 32) - 1
        self.prime = 4294967311
        self.a = rng.randint(1, self.max_val, size=num_perm, dtype=np.uint64)
        self.b = rng.randint(0, self.max_val, size=num_perm, dtype=np.uint64)

    def compute_signature(self, shingles: Set[int]) -> np.ndarray:
        """Compute MinHash signature vector for a set of hashed shingles."""
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.uint64)

        shingle_arr = np.array(list(shingles), dtype=np.uint64)[:, None]  # (S, 1)
        # Vectorized hash computation: (S, num_perm)
        hashes = (shingle_arr * self.a + self.b) % self.prime
        return np.min(hashes, axis=0)  # (num_perm,)

    @staticmethod
    def jaccard_similarity(sig1: np.ndarray, sig2: np.ndarray) -> float:
        """Estimate Jaccard similarity between two MinHash signatures."""
        return float(np.mean(sig1 == sig2))


class PipelineDeduplicator:
    """
    Multi-Tier Deduplicator executing Exact and MinHash Near Deduplication.
    """

    def __init__(
        self,
        enable_exact: bool = True,
        enable_near: bool = True,
        minhash_threshold: float = 0.85,
        shingle_size: int = 5,
        num_perm: int = 64,
    ) -> None:
        self.enable_exact = enable_exact
        self.enable_near = enable_near
        self.minhash_threshold = minhash_threshold
        self.shingle_size = shingle_size

        # Exact dedup hash set
        self.seen_exact_hashes: Set[str] = set()

        # MinHash index
        self.minhash = MinHash(num_perm=num_perm)
        self.seen_signatures: List[np.ndarray] = []

        # Statistics
        self.total_seen: int = 0
        self.exact_dups: int = 0
        self.near_dups: int = 0

    def _get_shingles(self, text: str) -> Set[int]:
        """Generate word 5-gram shingles as 32-bit integer hashes."""
        words = text.lower().split()
        if len(words) < self.shingle_size:
            return {int(hashlib.md5(w.encode()).hexdigest()[:8], 16) for w in words}

        shingles = set()
        for i in range(len(words) - self.shingle_size + 1):
            shingle_str = " ".join(words[i : i + self.shingle_size])
            h = int(hashlib.md5(shingle_str.encode()).hexdigest()[:8], 16)
            shingles.add(h)
        return shingles

    def is_duplicate(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if document is an exact or near duplicate.
        
        Returns:
            (is_duplicate_bool, reason_or_None)
        """
        self.total_seen += 1

        # 1. Exact SHA-256 Deduplication
        if self.enable_exact:
            doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if doc_hash in self.seen_exact_hashes:
                self.exact_dups += 1
                return True, "EXACT_DUPLICATE"
            self.seen_exact_hashes.add(doc_hash)

        # 2. MinHash LSH Near Deduplication
        if self.enable_near:
            shingles = self._get_shingles(text)
            sig = self.minhash.compute_signature(shingles)

            for existing_sig in self.seen_signatures:
                sim = MinHash.jaccard_similarity(sig, existing_sig)
                if sim >= self.minhash_threshold:
                    self.near_dups += 1
                    return True, f"NEAR_DUPLICATE (similarity={sim:.2f})"

            self.seen_signatures.append(sig)

        return False, None

    @property
    def statistics(self) -> Dict[str, Any]:
        return {
            "total_documents_seen": self.total_seen,
            "exact_duplicates_removed": self.exact_dups,
            "near_duplicates_removed": self.near_dups,
            "total_kept": self.total_seen - self.exact_dups - self.near_dups,
        }
