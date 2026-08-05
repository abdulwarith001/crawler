"""
Decoder engine for reconstructing text strings from token IDs.
"""

from typing import List
from .vocabulary import Vocabulary


class Decoder:
    """
    Decodes integer token IDs back into readable text strings.
    """

    def __init__(self, vocab: Vocabulary) -> None:
        self.vocab = vocab

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """
        Reconstruct readable UTF-8 string from a list of token IDs.
        
        Args:
            token_ids: List of integer token IDs.
            skip_special_tokens: If True, omits special token strings like <pad>, <bos>.
            
        Returns:
            Decoded text string.
        """
        byte_chunks: List[bytes] = []

        for tid in token_ids:
            if self.vocab.is_special(tid):
                if not skip_special_tokens:
                    spec_str = self.vocab.get_special_token_str(tid)
                    if spec_str:
                        byte_chunks.append(spec_str.encode("utf-8"))
            else:
                tok_bytes = self.vocab.get_token(tid)
                if tok_bytes is not None:
                    byte_chunks.append(tok_bytes)

        full_bytes = b"".join(byte_chunks)
        return full_bytes.decode("utf-8", errors="replace")
