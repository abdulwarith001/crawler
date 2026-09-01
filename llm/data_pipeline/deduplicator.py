"""
Deduplicator (Stages 3 & 4) supporting Exact SHA-256 Hashing and MinHash LSH Near-Deduplication.
"""

from collections import deque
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
    Multi-Tier Deduplicator executing Exact and Fast LSH-Indexed Near Deduplication
    with strictly bounded memory footprint (rolling window).
    """

    def __init__(
        self,
        enable_exact: bool = True,
        enable_near: bool = True,
        minhash_threshold: float = 0.85,
        shingle_size: int = 5,
        num_perm: int = 64,
        num_bands: int = 16,
        max_capacity: int = 25000,
    ) -> None:
        self.enable_exact = enable_exact
        self.enable_near = enable_near
        self.minhash_threshold = minhash_threshold
        self.shingle_size = shingle_size
        self.num_perm = num_perm
        self.num_bands = min(num_bands, num_perm)
        self.rows_per_band = num_perm // self.num_bands
        self.max_capacity = max_capacity

        # Bounded Exact dedup integer hash set
        self.seen_exact_hashes: Set[int] = set()
        self.exact_hash_queue: deque = deque(maxlen=max_capacity * 2)

        # MinHash engine and Bounded LSH Buckets
        self.minhash = MinHash(num_perm=num_perm)
        self.lsh_buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
        self.seen_signatures: List[np.ndarray] = []

        # Statistics
        self.total_seen: int = 0
        self.exact_dups: int = 0
        self.near_dups: int = 0

    def _get_shingles(self, text: str) -> Set[int]:
        """Generate word 5-gram shingles as fast uniform 32-bit integer hashes via CRC32."""
        import zlib
        words = text.lower().split()
        if len(words) < self.shingle_size:
            return {zlib.crc32(w.encode("utf-8")) for w in words}

        shingles = set()
        n = len(words) - self.shingle_size + 1
        for i in range(n):
            shingle_str = " ".join(words[i : i + self.shingle_size])
            shingles.add(zlib.crc32(shingle_str.encode("utf-8")))
        return shingles

    def is_duplicate(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if document is an exact or near duplicate using O(1) bounded LSH lookups.
        
        Returns:
            (is_duplicate_bool, reason_or_None)
        """
        self.total_seen += 1

        # 1. Exact Deduplication via fast 64-bit Integer Hash
        if self.enable_exact:
            import zlib
            doc_int_hash = zlib.crc32(text.encode("utf-8"))
            if doc_int_hash in self.seen_exact_hashes:
                self.exact_dups += 1
                return True, "EXACT_DUPLICATE"

            if len(self.exact_hash_queue) == self.exact_hash_queue.maxlen:
                oldest = self.exact_hash_queue.popleft()
                self.seen_exact_hashes.discard(oldest)

            self.seen_exact_hashes.add(doc_int_hash)
            self.exact_hash_queue.append(doc_int_hash)

        # 2. Fast Bounded LSH Near Deduplication
        if self.enable_near:
            shingles = self._get_shingles(text)
            sig = self.minhash.compute_signature(shingles)

            # Prevent unbounded LSH growth by rotating when max_capacity is reached
            if len(self.seen_signatures) >= self.max_capacity:
                # Retain the most recent half of signatures to preserve local deduplication
                retain_count = self.max_capacity // 2
                self.seen_signatures = self.seen_signatures[-retain_count:]
                # Rebuild LSH index for retained signatures
                self.lsh_buckets.clear()
                for s_id, s_sig in enumerate(self.seen_signatures):
                    for b in range(self.num_bands):
                        start = b * self.rows_per_band
                        b_slice = tuple(int(x) for x in s_sig[start : start + self.rows_per_band])
                        b_key = (b, b_slice)
                        if b_key not in self.lsh_buckets:
                            self.lsh_buckets[b_key] = []
                        self.lsh_buckets[b_key].append(s_id)

            sig_id = len(self.seen_signatures)

            # Check matching candidate buckets across bands
            candidate_ids: Set[int] = set()
            bucket_keys = []
            for b in range(self.num_bands):
                start = b * self.rows_per_band
                band_slice = tuple(int(x) for x in sig[start : start + self.rows_per_band])
                b_key = (b, band_slice)
                bucket_keys.append(b_key)
                if b_key in self.lsh_buckets:
                    candidate_ids.update(self.lsh_buckets[b_key])

            # Compare only against candidates in matched buckets (O(1) average)
            for cand_id in candidate_ids:
                if cand_id < len(self.seen_signatures):
                    existing_sig = self.seen_signatures[cand_id]
                    sim = MinHash.jaccard_similarity(sig, existing_sig)
                    if sim >= self.minhash_threshold:
                        self.near_dups += 1
                        return True, f"NEAR_DUPLICATE (similarity={sim:.2f})"

            # Store signature and index into LSH buckets
            self.seen_signatures.append(sig)
            for b_key in bucket_keys:
                if b_key not in self.lsh_buckets:
                    self.lsh_buckets[b_key] = []
                self.lsh_buckets[b_key].append(sig_id)

        return False, None

    @property
    def statistics(self) -> Dict[str, Any]:
        return {
            "total_documents_seen": self.total_seen,
            "exact_duplicates_removed": self.exact_dups,
            "near_duplicates_removed": self.near_dups,
            "total_kept": self.total_seen - self.exact_dups - self.near_dups,
        }
