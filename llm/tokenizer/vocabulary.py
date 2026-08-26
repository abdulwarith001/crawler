"""
Vocabulary module for mapping between token bytes/strings and integer IDs.
"""

from typing import Any, Dict, List, Optional, Set, Tuple


class Vocabulary:
    """
    Manages the mapping between token representations (bytes/strings) and integer IDs.
    
    Supports:
    - Special tokens (<pad>, <unk>, <bos>, <eos>, <mask animate>).
    - Base byte tokens (0..255).
    - Subword tokens created via BPE merges.
    - Bidirectional lookup (token -> id, id -> token).
    - Frequency tracking and statistics.
    """

    def __init__(self, special_tokens: Optional[List[str]] = None) -> None:
        self._token_to_id: Dict[bytes, int] = {}
        self._id_to_token: Dict[int, bytes] = {}
        
        self._special_token_to_id: Dict[str, int] = {}
        self._id_to_special_token: Dict[int, str] = {}
        
        self._token_frequencies: Dict[bytes, int] = {}

        # 1. Register special tokens first
        if special_tokens:
            for token_str in special_tokens:
                self.add_special_token(token_str)

        # 2. Register base 256 byte tokens (0..255)
        for b in range(256):
            token_bytes = bytes([b])
            self.add_token(token_bytes)

    def add_special_token(self, token_str: str) -> int:
        """
        Register a special token string and assign it the next available ID.
        """
        token_bytes = token_str.encode("utf-8")
        if token_bytes in self._token_to_id:
            return self._token_to_id[token_bytes]

        next_id = len(self._id_to_token)
        self._token_to_id[token_bytes] = next_id
        self._id_to_token[next_id] = token_bytes
        
        self._special_token_to_id[token_str] = next_id
        self._id_to_special_token[next_id] = token_str
        return next_id

    def add_token(self, token_bytes: bytes, count: int = 0) -> int:
        """
        Add a token byte sequence to the vocabulary.
        
        Args:
            token_bytes: Raw byte representation of the token.
            count: Frequency count of the token.
            
        Returns:
            The assigned integer token ID.
        """
        if token_bytes in self._token_to_id:
            token_id = self._token_to_id[token_bytes]
            if count > 0:
                self._token_frequencies[token_bytes] = self._token_frequencies.get(token_bytes, 0) + count
            return token_id

        next_id = len(self._id_to_token)
        self._token_to_id[token_bytes] = next_id
        self._id_to_token[next_id] = token_bytes
        if count > 0:
            self._token_frequencies[token_bytes] = count
        return next_id

    def get_id(self, token_bytes: bytes) -> Optional[int]:
        """Lookup ID for a given byte token."""
        return self._token_to_id.get(token_bytes)

    def get_token(self, token_id: int) -> Optional[bytes]:
        """Lookup byte token for a given ID."""
        return self._id_to_token.get(token_id)

    def get(self, token: Any, default: Optional[int] = None) -> Optional[int]:
        """Lookup ID for string or byte token, returning default if not found."""
        if isinstance(token, str):
            if token in self._special_token_to_id:
                return self._special_token_to_id[token]
            token_bytes = token.encode("utf-8")
            return self._token_to_id.get(token_bytes, default)
        elif isinstance(token, bytes):
            return self._token_to_id.get(token, default)
        return default

    def __getitem__(self, token: Any) -> int:
        res = self.get(token)
        if res is None:
            raise KeyError(f"Token '{token}' not found in vocabulary.")
        return res

    def is_special(self, token_id: int) -> bool:
        """Check if a given token ID is a special token."""
        return token_id in self._id_to_special_token

    def get_special_token_str(self, token_id: int) -> Optional[str]:
        """Get human-readable special token string if token_id is special."""
        return self._id_to_special_token.get(token_id)

    def update_frequency(self, token_bytes: bytes, count: int = 1) -> None:
        """Increment frequency count for a token."""
        self._token_frequencies[token_bytes] = self._token_frequencies.get(token_bytes, 0) + count

    def __len__(self) -> int:
        return len(self._id_to_token)

    def __contains__(self, token_bytes: bytes) -> bool:
        return token_bytes in self._token_to_id

    def get_stats(self) -> Dict[str, Any]:
        """
        Compute statistics about the vocabulary.
        """
        total_vocab_size = len(self._id_to_token)
        special_count = len(self._special_token_to_id)
        subword_count = total_vocab_size - special_count - 256

        # Token length metrics (excluding special tokens)
        lengths = [len(tok) for tok in self._token_to_id.keys()]
        avg_len = sum(lengths) / len(lengths) if lengths else 0.0
        max_len = max(lengths) if lengths else 0

        # Most frequent tokens
        top_frequent = sorted(
            self._token_frequencies.items(),
            key=lambda item: item[1],
            reverse=True
        )[:10]

        top_frequent_readable = [
            {"token": tok.decode("utf-8", errors="replace"), "count": cnt}
            for tok, cnt in top_frequent
        ]

        return {
            "total_vocab_size": total_vocab_size,
            "special_tokens_count": special_count,
            "base_byte_tokens_count": 256,
            "bpe_merged_tokens_count": max(0, subword_count),
            "average_token_length_bytes": round(avg_len, 2),
            "max_token_length_bytes": max_len,
            "top_10_most_frequent": top_frequent_readable,
        }
