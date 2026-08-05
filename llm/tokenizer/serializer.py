"""
Serialization engine for persisting and loading tokenizer artifacts.
"""

import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple
from .config import NormalizerConfig, TokenizerConfig
from .vocabulary import Vocabulary


def bytes_to_unicode() -> Dict[int, str]:
    """
    GPT-2 standard byte-to-unicode character mapping table.
    Maps all 256 bytes to printable Unicode characters to ensure
    valid UTF-8 strings in json/txt without control character corruption.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def unicode_to_bytes() -> Dict[str, int]:
    """Inverse mapping of bytes_to_unicode."""
    b2u = bytes_to_unicode()
    return {v: k for k, v in b2u.items()}


class TokenizerSerializer:
    """
    Handles saving and loading tokenizer state to/from disk artifacts:
    - tokenizer.json
    - vocab.json
    - merges.txt
    - metadata.json
    """

    def __init__(self) -> None:
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = unicode_to_bytes()

    def _bytes_to_str(self, b_seq: bytes) -> str:
        """Convert a byte sequence to a printable Unicode string using GPT-2 mapping."""
        return "".join(self.byte_encoder[b] for b in b_seq)

    def _str_to_bytes(self, s: str) -> bytes:
        """Convert a printable Unicode string back to raw bytes using inverse GPT-2 mapping."""
        return bytes(self.byte_decoder[c] for c in s)

    def save(
        self,
        output_dir: str,
        vocab: Vocabulary,
        merges: List[Tuple[bytes, bytes]],
        config: TokenizerConfig,
        stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save tokenizer state into directory containing output artifacts:
        - tokenizer.json
        - vocab.json
        - merges.txt
        - metadata.json
        - tokenizer.stats.json
        """
        os.makedirs(output_dir, exist_ok=True)

        # 1. Generate vocab.json
        vocab_dict: Dict[str, int] = {}
        for token_id in range(len(vocab)):
            if vocab.is_special(token_id):
                spec_str = vocab.get_special_token_str(token_id)
                if spec_str:
                    vocab_dict[spec_str] = token_id
            else:
                tok_bytes = vocab.get_token(token_id)
                if tok_bytes is not None:
                    encoded_str = self._bytes_to_str(tok_bytes)
                    vocab_dict[encoded_str] = token_id

        vocab_json_path = os.path.join(output_dir, "vocab.json")
        with open(vocab_json_path, "w", encoding="utf-8") as f:
            json.dump(vocab_dict, f, indent=2, ensure_ascii=False)

        # 2. Generate merges.txt
        merges_txt_path = os.path.join(output_dir, "merges.txt")
        with open(merges_txt_path, "w", encoding="utf-8") as f:
            f.write("#version: 0.2 - BPE Merges\n")
            for p1, p2 in merges:
                str_p1 = self._bytes_to_str(p1)
                str_p2 = self._bytes_to_str(p2)
                f.write(f"{str_p1} {str_p2}\n")

        # 3. Generate metadata.json
        special_tokens_map = {
            t: vocab.get_id(t.encode("utf-8"))
            for t in config.special_tokens
            if vocab.get_id(t.encode("utf-8")) is not None
        }
        metadata = {
            "version": "1.0.0",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "vocab_size": len(vocab),
            "target_vocab_size": config.vocab_size,
            "special_tokens": config.special_tokens,
            "special_tokens_map": special_tokens_map,
            "normalizer_config": asdict(config.normalizer_config),
        }
        metadata_path = os.path.join(output_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        # 4. Generate tokenizer.json (Unified Master Document)
        unified_data = {
            "version": "1.0.0",
            "metadata": metadata,
            "vocab": vocab_dict,
            "merges": [f"{self._bytes_to_str(p1)} {self._bytes_to_str(p2)}" for p1, p2 in merges],
        }
        tokenizer_json_path = os.path.join(output_dir, "tokenizer.json")
        with open(tokenizer_json_path, "w", encoding="utf-8") as f:
            json.dump(unified_data, f, indent=2, ensure_ascii=False)

        # 5. Generate tokenizer.stats.json
        if stats is not None:
            stats_path = os.path.join(output_dir, "tokenizer.stats.json")
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)

    def load(self, model_dir: str) -> Tuple[Vocabulary, List[Tuple[bytes, bytes]], TokenizerConfig]:
        """
        Load tokenizer state from directory artifacts.
        
        Args:
            model_dir: Path to directory containing tokenizer artifacts.
            
        Returns:
            Tuple of (Vocabulary, list of merge tuples, TokenizerConfig).
        """
        metadata_path = os.path.join(model_dir, "metadata.json")
        vocab_path = os.path.join(model_dir, "vocab.json")
        merges_path = os.path.join(model_dir, "merges.txt")

        if not os.path.exists(metadata_path) or not os.path.exists(vocab_path) or not os.path.exists(merges_path):
            raise FileNotFoundError(f"Missing required tokenizer artifacts in {model_dir}")

        # 1. Load metadata and config
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        norm_cfg_dict = metadata.get("normalizer_config", {})
        norm_config = NormalizerConfig(**norm_cfg_dict)
        config = TokenizerConfig(
            vocab_size=metadata.get("target_vocab_size", 32000),
            special_tokens=metadata.get("special_tokens", ["<pad>", "<unk>", "<bos>", "<eos>", "<mask animate>".replace(" animate", "")]),
            normalizer_config=norm_config,
        )

        # 2. Load vocab.json
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_dict: Dict[str, int] = json.load(f)

        # Sort vocab items by assigned integer ID
        sorted_vocab_items = sorted(vocab_dict.items(), key=lambda item: item[1])

        vocab = Vocabulary(special_tokens=[])
        # Clear default base byte initialization to reconstruct exact saved state
        vocab._token_to_id.clear()
        vocab._id_to_token.clear()
        vocab._special_token_to_id.clear()
        vocab._id_to_special_token.clear()

        special_tokens_set = set(config.special_tokens)

        for tok_str, tok_id in sorted_vocab_items:
            if tok_str in special_tokens_set:
                vocab.add_special_token(tok_str)
            else:
                raw_bytes = self._str_to_bytes(tok_str)
                vocab._token_to_id[raw_bytes] = tok_id
                vocab._id_to_token[tok_id] = raw_bytes

        # 3. Load merges.txt
        merges: List[Tuple[bytes, bytes]] = []
        with open(merges_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    p1_bytes = self._str_to_bytes(parts[0])
                    p2_bytes = self._str_to_bytes(parts[1])
                    merges.append((p1_bytes, p2_bytes))

        return vocab, merges, config
