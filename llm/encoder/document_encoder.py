"""
Document Encoder module for tokenizing individual documents.
"""

from typing import List, Optional
from llm.tokenizer.tokenizer import Tokenizer
from .corpus_reader import Document


class DocumentEncoder:
    """
    Encodes individual text documents into integer token IDs using a pre-trained Tokenizer.
    
    Responsibility:
    - Receive a single Document (or text string).
    - Delegate text-to-ID conversion to Tokenizer.encode().
    - Optionally append End-Of-Sequence (<eos>) token ID to delimit document boundaries.
    - Filter out empty outputs.
    
    Design Note:
    DocumentEncoder operates strictly in-memory on individual documents.
    It has zero awareness of files, streams, dataset splits, or disk serialization.
    """

    def __init__(self, tokenizer: Tokenizer, append_eos: bool = True) -> None:
        """
        Initialize DocumentEncoder.
        
        Args:
            tokenizer: Loaded, trained Tokenizer instance.
            append_eos: If True, appends the <eos> token ID to the end of non-empty token sequences.
        """
        self.tokenizer = tokenizer
        self.append_eos = append_eos

        # Resolve <eos> token ID from tokenizer vocabulary
        self.eos_token_id: Optional[int] = tokenizer.vocab.get_id(b"<eos>")

    def encode_document(self, document: any) -> List[int]:
        """
        Encode a Document object, raw string, or dict into a list of token IDs.
        
        Args:
            document: Document instance, dict, or string containing text.
            
        Returns:
            List of integer token IDs (with optional trailing <eos> ID).
        """
        if not document:
            return []

        if isinstance(document, str):
            text = document
        elif hasattr(document, "text"):
            text = document.text
        elif isinstance(document, dict):
            text = document.get("text", "")
        else:
            text = str(document)

        if not text or not text.strip():
            return []

        # Encode text via Tokenizer public API
        token_ids: List[int] = self.tokenizer.encode(text, allowed_special=True)

        if not token_ids:
            return []

        # Append <eos> boundary token if configured and valid EOS ID exists
        if self.append_eos and self.eos_token_id is not None:
            token_ids.append(self.eos_token_id)

        return token_ids

    def encode_text(self, text: str) -> List[int]:
        """
        Convenience method to encode raw text string.
        """
        dummy_doc = Document(line_number=1, text=text)
        return self.encode_document(dummy_doc)
