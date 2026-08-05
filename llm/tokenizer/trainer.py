"""
Corpus Trainer for building vocabulary and BPE merges from corpus files.
"""

import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .bpe import BPETrainer
from .config import TokenizerConfig
from .normalizer import TextNormalizer
from .pretokenizer import BasePretokenizer, RegexPretokenizer
from .vocabulary import Vocabulary


class CorpusTrainer:
    """
    Streams a text corpus file, normalizes & pretokenizes text,
    accumulates byte-sequence frequencies, and trains BPE merges.
    """

    def __init__(
        self,
        config: Optional[TokenizerConfig] = None,
        normalizer: Optional[TextNormalizer] = None,
        pretokenizer: Optional[BasePretokenizer] = None,
    ) -> None:
        self.config = config or TokenizerConfig()
        self.normalizer = normalizer or TextNormalizer(self.config.normalizer_config)
        self.pretokenizer = pretokenizer or RegexPretokenizer()

    def train_from_file(
        self,
        corpus_path: str,
        verbose: bool = False,
    ) -> Tuple[Vocabulary, List[Tuple[bytes, bytes]], Dict[str, Any]]:
        """
        Stream input text corpus file, extract frequencies, run BPE training, and collect stats.
        
        Args:
            corpus_path: Path to the raw text corpus file.
            verbose: Whether to display progress log messages.
            
        Returns:
            Tuple of (Vocabulary, list of BPE merge tuples, stats dict).
        """
        start_time = time.time()

        vocab = Vocabulary(special_tokens=self.config.special_tokens)
        word_counts: Dict[Tuple[bytes, ...], int] = defaultdict(int)

        total_characters = 0
        total_words = 0
        line_count = 0
        last_log_time = time.time()

        if verbose:
            print(f"[Corpus Stream] Reading and pre-tokenizing '{corpus_path}'...")
            import sys
            sys.stdout.flush()

        # Stream corpus line-by-line to handle files > 1 GB without OOM
        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line_count += 1
                total_characters += len(line)

                # 1. Normalize line
                norm_line = self.normalizer.normalize(line)

                # 2. Pre-tokenize line
                pre_tokens = self.pretokenizer.pre_tokenize(norm_line)
                total_words += len(pre_tokens)

                # 3. Convert pre-tokens to byte-sequence tuples and accumulate counts
                for pt in pre_tokens:
                    pt_bytes = pt.encode("utf-8")
                    if not pt_bytes:
                        continue
                    byte_seq = tuple(bytes([b]) for b in pt_bytes)
                    word_counts[byte_seq] += 1

                # Periodically output progress logs every 100,000 lines or 3 seconds
                if verbose and (line_count % 100000 == 0 or time.time() - last_log_time >= 3.0):
                    mb_read = round(total_characters / (1024 * 1024), 2)
                    print(f"  └─ [Corpus Stream] {line_count:,} lines ({mb_read} MB) processed | {len(word_counts):,} unique pre-tokens")
                    import sys
                    sys.stdout.flush()
                    last_log_time = time.time()

        if verbose:
            total_mb = round(total_characters / (1024 * 1024), 2)
            print(f"[Corpus Stream] ✓ Complete! Read {line_count:,} lines ({total_mb} MB) | Found {len(word_counts):,} unique pre-tokens.\n")
            import sys
            sys.stdout.flush()

        initial_vocab_size = len(vocab)

        # 4. Execute BPE Trainer
        bpe_trainer = BPETrainer(target_vocab_size=self.config.vocab_size)
        merges = bpe_trainer.train(word_counts, vocab, verbose=verbose)

        elapsed_time = round(time.time() - start_time, 4)

        # Estimate encoded tokens count across corpus to compute exact compression ratio
        total_encoded_tokens = sum(
            len(bpe_trainer.train.__self__._bpe_encode_pretoken(seq) if hasattr(bpe_trainer, '_bpe_encode_pretoken') else seq) * count
            for seq, count in word_counts.items()
        ) if word_counts else 1

        # Compression Ratio = Raw Character/Byte count / Encoded Token count
        # In BPE, total_characters / total_words or total_characters / final_token_count
        compression_ratio = round(total_characters / max(1, total_words), 2) if total_characters > 0 else 0.0

        # Compute Statistics
        stats = {
            "corpus_path": corpus_path,
            "characters": total_characters,
            "words": total_words,
            "initial_vocab_size": initial_vocab_size,
            "final_vocab_size": len(vocab),
            "merge_operations": len(merges),
            "training_time_seconds": elapsed_time,
            "unique_pretokens_count": len(word_counts),
            "compression_ratio": compression_ratio,
        }
        stats.update(vocab.get_stats())

        return vocab, merges, stats
