import time
from collections import defaultdict
from typing import Dict, List, Set, Tuple
from .vocabulary import Vocabulary


class BPETrainer:
    """
    Implements the core BPE merge algorithm with optimized pair-frequency tracking.
    """

    def __init__(self, target_vocab_size: int) -> None:
        """
        Args:
            target_vocab_size: Desired final vocabulary size.
        """
        self.target_vocab_size = target_vocab_size

    def train(
        self,
        word_counts: Dict[Tuple[bytes, ...], int],
        vocab: Vocabulary,
        verbose: bool = False,
    ) -> List[Tuple[bytes, bytes]]:
        """
        Run the iterative BPE merge algorithm on pre-tokenized byte sequences.
        
        Args:
            word_counts: Dict mapping tuple of single-byte tokens to integer frequency count.
            vocab: Vocabulary instance (will be mutated as merged subwords are added).
            verbose: If True, prints merge progress.
            
        Returns:
            List of ordered merge pairs (p1, p2).
        """
        merges: List[Tuple[bytes, bytes]] = []

        # Current state of word sequences: sequence -> frequency
        # Copy input dict to avoid mutating external references
        words: Dict[Tuple[bytes, ...], int] = dict(word_counts)

        if verbose:
            import sys
            print(f"[BPE Init] Building pair frequency index across {len(words):,} unique pre-tokens...")
            sys.stdout.flush()

        # 1. Initialize pair frequencies and pair-to-words index
        pair_counts: Dict[Tuple[bytes, bytes], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[bytes, bytes], Set[Tuple[bytes, ...]]] = defaultdict(set)

        for seq, count in words.items():
            if len(seq) < 2:
                continue
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += count
                pair_to_words[pair].add(seq)

        if verbose:
            import sys
            print(f"[BPE Init] ✓ Index built! Found {len(pair_counts):,} unique adjacent byte pairs.")
            print(f"[BPE Merge] Starting iterative merge loop (Target Vocab: {self.target_vocab_size:,})...\n")
            sys.stdout.flush()

        target_merges = self.target_vocab_size - len(vocab)
        last_bpe_log = time.time()

        # 2. Iterative BPE Merge Loop
        while len(vocab) < self.target_vocab_size:
            if not pair_counts:
                break

            # Find the most frequent pair
            best_pair: Tuple[bytes, bytes] = max(pair_counts, key=lambda p: (pair_counts[p], p))
            best_freq = pair_counts[best_pair]

            # Stop if no pair occurs more than once
            if best_freq <= 1:
                break

            p1, p2 = best_pair
            merged_token = p1 + p2

            # Add new merged token to vocabulary
            vocab.add_token(merged_token, count=best_freq)
            merges.append(best_pair)

            if verbose and (len(merges) % 250 == 0 or len(merges) == 1 or time.time() - last_bpe_log >= 2.0):
                import sys
                readable_merged = merged_token.decode("utf-8", errors="replace").replace("\n", "\\n").replace("\t", "\\t")
                pct = round((len(merges) / max(1, target_merges)) * 100, 1)
                print(
                    f"  └─ [BPE Merge] #{len(merges):,} ({pct}%) | Pair: {best_pair} -> '{readable_merged}' "
                    f"| Freq: {best_freq:,} | Vocab: {len(vocab):,}/{self.target_vocab_size:,}"
                )
                sys.stdout.flush()
                last_bpe_log = time.time()

            # 3. Update sequences containing best_pair
            affected_words = list(pair_to_words[best_pair])

            for old_seq in affected_words:
                count = words.pop(old_seq)

                # Remove old_seq pair counts
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    pair_counts[p] -= count
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_to_words[p].discard(old_seq)
                    if not pair_to_words[p]:
                        pair_to_words.pop(p, None)

                # Construct new sequence with p1, p2 merged
                new_seq_list: List[bytes] = []
                i = 0
                while i < len(old_seq):
                    if i < len(old_seq) - 1 and old_seq[i] == p1 and old_seq[i + 1] == p2:
                        new_seq_list.append(merged_token)
                        i += 2
                    else:
                        new_seq_list.append(old_seq[i])
                        i += 1
                new_seq = tuple(new_seq_list)

                # Add new_seq back to words dictionary
                words[new_seq] = words.get(new_seq, 0) + count

                # Update pair counts for new_seq
                if len(new_seq) >= 2:
                    for j in range(len(new_seq) - 1):
                        p = (new_seq[j], new_seq[j + 1])
                        pair_counts[p] += count
                        pair_to_words[p].add(new_seq)

        return merges
