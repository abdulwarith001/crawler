"""
Encoder engine for converting text strings to token IDs.
"""

import re
from typing import Dict, List, Optional, Set, Tuple
from .config import NormalizerConfig, TokenizerConfig
from .normalizer import TextNormalizer
from .pretokenizer import BasePretokenizer, RegexPretokenizer
from .vocabulary import Vocabulary


class Encoder:
    """
    Encodes normalized text into integer token IDs using BPE merge ranks.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        merges: List[Tuple[bytes, bytes]],
        normalizer: Optional[TextNormalizer] = None,
        pretokenizer: Optional[BasePretokenizer] = None,
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.normalizer = normalizer or TextNormalizer()
        self.pretokenizer = pretokenizer or RegexPretokenizer()

        # Map merge pair to its priority rank (0 is highest priority)
        self.bpe_ranks: Dict[Tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(merges)
        }

        # Build regex for special tokens if any exist
        self.special_tokens_map: Dict[str, int] = {}
        for token_id in range(len(vocab)):
            spec_str = vocab.get_special_token_str(token_id)
            if spec_str:
                self.special_tokens_map[spec_str] = token_id

        self.special_regex: Optional[re.Pattern] = None
        if self.special_tokens_map:
            # Sort keys by length descending to match longer special tokens first
            sorted_specials = sorted(self.special_tokens_map.keys(), key=len, reverse=True)
            pattern = "(" + "|".join(re.escape(s) for s in sorted_specials) + ")"
            self.special_regex = re.compile(pattern)

        # Fast memoization cache for frequent pretokens (functions, keywords, common words)
        self._bpe_cache: Dict[bytes, List[bytes]] = {}

    def encode(self, text: str, allowed_special: bool = True) -> List[int]:
        """
        Encode string text into a list of integer token IDs.
        
        Args:
            text: Raw input text string.
            allowed_special: Whether to recognize and encode special token strings.
            
        Returns:
            List of integer token IDs.
        """
        if not text:
            return []

        token_ids: List[int] = []

        # If allowed_special and special tokens exist, partition text by special tokens
        if allowed_special and self.special_regex:
            parts = self.special_regex.split(text)
            for part in parts:
                if not part:
                    continue
                if part in self.special_tokens_map:
                    token_ids.append(self.special_tokens_map[part])
                else:
                    token_ids.extend(self._encode_chunk(part))
        else:
            token_ids.extend(self._encode_chunk(text))

        return token_ids

    def _encode_chunk(self, text_chunk: str) -> List[int]:
        """
        Normalize, pre-tokenize, apply BPE merges, and map to token IDs.
        """
        normalized_text = self.normalizer.normalize(text_chunk)
        pre_tokens = self.pretokenizer.pre_tokenize(normalized_text)

        token_ids: List[int] = []
        unk_id = self.vocab.get_id(b"<unk>")

        for pt in pre_tokens:
            pt_bytes = pt.encode("utf-8")
            if not pt_bytes:
                continue

            merged_bytes_list = self._bpe_encode_pretoken(pt_bytes)
            for b_tok in merged_bytes_list:
                tok_id = self.vocab.get_id(b_tok)
                if tok_id is not None:
                    token_ids.append(tok_id)
                elif unk_id is not None:
                    token_ids.append(unk_id)
                else:
                    # Fallback to single bytes if unk_id is not registered
                    for single_byte in b_tok:
                        sb_id = self.vocab.get_id(bytes([single_byte]))
                        if sb_id is not None:
                            token_ids.append(sb_id)

        return token_ids

    def _bpe_encode_pretoken(self, pt_bytes: bytes) -> List[bytes]:
        """
        Iteratively merge adjacent byte tokens according to BPE rank priorities.
        Uses high-speed dictionary memoization for instant constant-time lookup.
        """
        if pt_bytes in self._bpe_cache:
            return self._bpe_cache[pt_bytes]

        # Guard against pathological degenerate strings > 1024 bytes
        if len(pt_bytes) > 1024:
            # Chunk large binary / base64 string into 512-byte slices
            result = []
            for i in range(0, len(pt_bytes), 512):
                result.extend(self._bpe_encode_pretoken(pt_bytes[i : i + 512]))
            return result

        symbols: List[bytes] = [bytes([b]) for b in pt_bytes]

        while len(symbols) >= 2:
            # Find the adjacent pair with the lowest (highest priority) BPE rank
            min_rank = float("inf")
            min_index = -1

            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < min_rank:
                    min_rank = rank
                    min_index = i

            # If no pair has a valid merge rank, we are done
            if min_index == -1:
                break

            # Merge the winning pair
            merged_symbol = symbols[min_index] + symbols[min_index + 1]
            symbols = (
                symbols[:min_index]
                + [merged_symbol]
                + symbols[min_index + 2 :]
            )

        # Cache result (bound cache to 300,000 unique entries to keep RAM minimal)
        if len(self._bpe_cache) < 300_000:
            self._bpe_cache[pt_bytes] = symbols

        return symbols
