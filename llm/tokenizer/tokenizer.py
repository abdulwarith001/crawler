"""
Public Tokenizer facade for training, encoding, decoding, saving, and loading.
"""

from typing import Any, Dict, List, Optional, Tuple
from .config import TokenizerConfig
from .decoder import Decoder
from .encoder import Encoder
from .normalizer import TextNormalizer
from .pretokenizer import BasePretokenizer, RegexPretokenizer
from .trainer import CorpusTrainer
from .vocabulary import Vocabulary


class Tokenizer:
    """
    Production-grade Tokenizer facade providing clean APIs for training,
    encoding, decoding, saving, and loading tokenizer models.
    """

    def __init__(
        self,
        config: Optional[TokenizerConfig] = None,
        vocab: Optional[Vocabulary] = None,
        merges: Optional[List[Tuple[bytes, bytes]]] = None,
    ) -> None:
        self.config = config or TokenizerConfig()
        self.normalizer = TextNormalizer(self.config.normalizer_config)
        self.pretokenizer = RegexPretokenizer()

        self.vocab: Vocabulary = vocab or Vocabulary(special_tokens=self.config.special_tokens)
        self.merges: List[Tuple[bytes, bytes]] = merges or []

        self._encoder: Optional[Encoder] = None
        self._decoder: Optional[Decoder] = None
        self.stats: Optional[Dict[str, Any]] = None

        if vocab and merges is not None:
            self._init_codecs()

    def _init_codecs(self) -> None:
        """Instantiate internal Encoder and Decoder components."""
        self._encoder = Encoder(
            vocab=self.vocab,
            merges=self.merges,
            normalizer=self.normalizer,
            pretokenizer=self.pretokenizer,
        )
        self._decoder = Decoder(vocab=self.vocab)

    def train(self, corpus_path: str, verbose: bool = False) -> Dict[str, Any]:
        """
        Train the tokenizer on an input text corpus file.
        
        Args:
            corpus_path: Path to raw input corpus file.
            verbose: Display progress log messages.
            
        Returns:
            Dictionary of training statistics.
        """
        trainer = CorpusTrainer(
            config=self.config,
            normalizer=self.normalizer,
            pretokenizer=self.pretokenizer,
        )
        self.vocab, self.merges, self.stats = trainer.train_from_file(corpus_path, verbose=verbose)
        self._init_codecs()
        return self.stats

    def encode(self, text: str, allowed_special: bool = True) -> List[int]:
        """
        Encode string text into a list of integer token IDs.
        """
        if self._encoder is None:
            raise RuntimeError("Tokenizer has not been trained or loaded yet.")
        return self._encoder.encode(text, allowed_special=allowed_special)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """
        Decode a list of integer token IDs into a readable text string.
        """
        if self._decoder is None:
            raise RuntimeError("Tokenizer has not been trained or loaded yet.")
        return self._decoder.decode(ids, skip_special_tokens=skip_special_tokens)

    def save(self, path: str) -> None:
        """
        Save tokenizer state and artifacts to disk.
        """
        # pyrefly: ignore [missing-import]
        from .serializer import TokenizerSerializer
        serializer = TokenizerSerializer()
        serializer.save(
            output_dir=path,
            vocab=self.vocab,
            merges=self.merges,
            config=self.config,
            stats=self.stats,
        )

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        """
        Load tokenizer state and artifacts from disk.
        Supports both custom format (metadata.json + vocab.json) and unified HF tokenizer.json.
        """
        import os
        tok_json = os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path
        meta_json = os.path.join(path, "metadata.json") if os.path.isdir(path) else ""

        # Fast unified tokenizer.json loading
        if os.path.exists(tok_json) and not os.path.exists(meta_json):
            try:
                from tokenizers import Tokenizer as HFTokenizer, decoders, pre_tokenizers
                hf_tok = HFTokenizer.from_file(tok_json)
                
                # Ensure ByteLevel decoder is active for proper space/UTF-8 decoding
                if hf_tok.decoder is None:
                    hf_tok.decoder = decoders.ByteLevel()
                # Ensure add_prefix_space=False to match cli/pretraining/train_tokenizer.py and prevent header token mismatch
                hf_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
                
                # Construct Tokenizer instance wrapping HF backend
                instance = cls()
                instance._hf_tok = hf_tok
                vocab_dict = hf_tok.get_vocab()
                instance.vocab = Vocabulary(special_tokens=[])
                instance.vocab._token_to_id = vocab_dict
                instance.vocab._id_to_token = {v: k.encode("utf-8") for k, v in vocab_dict.items()}
                
                # Override encode/decode to use fast HF backend
                instance.encode = lambda text, allowed_special=True: hf_tok.encode(text).ids
                instance.decode = lambda ids, skip_special_tokens=False: hf_tok.decode(ids, skip_special_tokens=skip_special_tokens)
                return instance
            except Exception:
                pass

        # pyrefly: ignore [missing-import]
        from .serializer import TokenizerSerializer
        serializer = TokenizerSerializer()
        vocab, merges, config = serializer.load(model_dir=path)
        
        instance = cls(config=config, vocab=vocab, merges=merges)
        return instance
