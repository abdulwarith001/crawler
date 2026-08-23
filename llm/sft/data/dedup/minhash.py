"""
MinHash / LSH Near-Duplicate Detector for SFT Data Platform.

Provides deterministic Jaccard similarity estimation without O(N^2) comparisons.
"""

import hashlib
import struct
from typing import Dict, List, Set


class MinHashDeduplicator:
    """
    MinHash-based near-duplicate detector over token n-grams.
    """

    def __init__(self, num_perm: int = 128, threshold: float = 0.85, seed: int = 42) -> None:
        self.num_perm = num_perm
        self.threshold = threshold
        self.seed = seed
        # Generate deterministic linear hash coefficients: h_i(x) = (a_i * x + b_i) % prime
        self.prime = 4294967311  # 2^32 + 15
        self.a_params: List[int] = []
        self.b_params: List[int] = []

        rng_state = seed
        for _ in range(num_perm):
            rng_state = (rng_state * 1664525 + 1013904223) % (2**32)
            self.a_params.append(rng_state | 1)
            rng_state = (rng_state * 1664525 + 1013904223) % (2**32)
            self.b_params.append(rng_state)

        # LSH index: band_idx -> band_hash -> list of sample_ids
        self.bands = 32
        self.rows_per_band = num_perm // self.bands
        self.lsh_buckets: Dict[int, Dict[int, List[str]]] = {b: {} for b in range(self.bands)}
        self.fingerprints: Dict[str, List[int]] = {}

    def _compute_minhash(self, text: str) -> List[int]:
        words = text.lower().split()
        if len(words) < 2:
            shingles = {hash(text) & 0xFFFFFFFF}
        else:
            shingles = set()
            for i in range(len(words) - 1):
                shingle = f"{words[i]} {words[i+1]}"
                h = int(hashlib.md5(shingle.encode("utf-8")).hexdigest()[:8], 16)
                shingles.add(h)

        sig = []
        for a, b in zip(self.a_params, self.b_params):
            min_val = self.prime
            for s in shingles:
                val = (a * s + b) % self.prime
                if val < min_val:
                    min_val = val
            sig.append(min_val)
        return sig

    def is_near_duplicate(self, sample_id: str, text: str) -> bool:
        sig = self._compute_minhash(text)
        candidates: Set[str] = set()

        for b in range(self.bands):
            start = b * self.rows_per_band
            band_tuple = tuple(sig[start:start + self.rows_per_band])
            band_hash = hash(band_tuple)
            if band_hash in self.lsh_buckets[b]:
                candidates.update(self.lsh_buckets[b][band_hash])

        for cand_id in candidates:
            cand_sig = self.fingerprints.get(cand_id)
            if cand_sig:
                matches = sum(1 for x, y in zip(sig, cand_sig) if x == y)
                sim = matches / self.num_perm
                if sim >= self.threshold:
                    return True

        # Register in index
        self.fingerprints[sample_id] = sig
        for b in range(self.bands):
            start = b * self.rows_per_band
            band_tuple = tuple(sig[start:start + self.rows_per_band])
            band_hash = hash(band_tuple)
            if band_hash not in self.lsh_buckets[b]:
                self.lsh_buckets[b][band_hash] = []
            self.lsh_buckets[b][band_hash].append(sample_id)

        return False
