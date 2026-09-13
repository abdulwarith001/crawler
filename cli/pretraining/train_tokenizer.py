#!/usr/bin/env python3
"""
CLI script for training the production-quality BPE Tokenizer Engine.

Usage example:
    python train_tokenizer.py \
        --input output/datasets/txt/train.txt \
        --vocab-size 32000 \
        --output models/v2_multisource/tokenizer \
        --verbose \
        --stats
"""

import argparse
import json
import os
import sys
from typing import List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.tokenizer.config import NormalizerConfig, TokenizerConfig
from llm.tokenizer.tokenizer import Tokenizer



def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Production-Quality BPE Tokenizer Training Engine"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to input raw text corpus file (default: output/datasets/txt/train.txt or output/corpus/corpus.jsonl)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="models/tokenizer",
        help="Directory path where tokenizer model artifacts will be saved",
    )
    parser.add_argument(
        "--vocab-size",
        "-v",
        type=int,
        default=32000,
        help="Target vocabulary size (e.g. 32000, 50000, 65536)",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="Convert corpus text to lowercase during normalization",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display detailed training progress and BPE merge logs",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="config/yaml/tokenizer/train.yaml",
        help="Path to YAML configuration file (e.g. config/yaml/tokenizer/train.yaml)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display corpus & vocabulary training statistics summary upon completion",
    )

    args = parser.parse_args(args_list)

    # Optional YAML config loading with fallback
    config_path = args.config
    if config_path and not os.path.exists(config_path) and os.path.exists("config/yaml/tokenizer.yaml"):
        config_path = "config/yaml/tokenizer.yaml"

    yaml_config = {}
    if config_path and os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                yaml_config = yaml.safe_load(f) or {}
        except ImportError:
            pass

    vocab_size = args.vocab_size if args.vocab_size != 32000 else yaml_config.get("vocab_size", args.vocab_size)
    output_dir = args.output if args.output != "models/tokenizer" else yaml_config.get("output_dir", args.output)
    special_tokens = yaml_config.get("special_tokens", ["<pad>", "<unk>", "<bos>", "<eos>"])

    input_path = args.input or yaml_config.get("input")
    if not input_path:
        candidates = [
            os.path.join("output", "tokenizer", "train.txt"),
            os.path.join("output", "final", "train.txt"),
            os.path.join("output", "datasets", "txt", "train.txt"),
            os.path.join("output", "corpus", "corpus.jsonl"),
        ]
        for cand in candidates:
            if os.path.exists(cand):
                input_path = cand
                break

    if not input_path or not os.path.exists(input_path):
        print(f"Error: Input corpus file '{input_path}' not found.", file=sys.stderr)
        return 1

    print("=================================================================")
    print("      Production BPE Tokenizer Training Engine (Python 3.12)    ")
    print("=================================================================")
    print(f"Corpus Input Path  : {input_path}")
    print(f"Target Vocab Size  : {vocab_size}")
    print(f"Model Output Path  : {output_dir}")
    print(f"Normalize Lowercase: {args.lowercase}")
    print("-----------------------------------------------------------------")

    # Construct Config
    norm_config = NormalizerConfig(
        lowercase=args.lowercase,
        unicode_normal_form=yaml_config.get("normalizer", "NFKC").upper(),
        normalize_whitespace=True,
        normalize_quotes=True,
        normalize_punctuation=True,
        preserve_indentation=True,
    )
    tokenizer_config = TokenizerConfig(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        normalizer_config=norm_config,
    )

    # Use ProductionPretokenizer with single-digit splitting & code runs if specified
    from llm.tokenizer.production_pretokenizer import ProductionPretokenizer
    pretokenizer = ProductionPretokenizer(
        special_tokens=special_tokens,
        split_digits=yaml_config.get("split_digits", True),
    )

    # Instantiate and Train Tokenizer
    tokenizer = Tokenizer(config=tokenizer_config)
    tokenizer.pretokenizer = pretokenizer
    
    import time
    print("\nStarting Corpus Training & BPE Merge Operations...")
    t0 = time.time()
    try:
        from tokenizers import Tokenizer as HFTokenizer, decoders, normalizers, pre_tokenizers
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer

        hf_tok = HFTokenizer(BPE(unk_token="<unk>"))
        norm_type = yaml_config.get("normalizer", "nfc").lower()
        hf_tok.normalizer = normalizers.NFKC() if norm_type == "nfkc" else normalizers.NFC()
        hf_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        hf_tok.decoder = decoders.ByteLevel()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        print(f"[Engine: Fast Rust BPE] Training {vocab_size:,} vocabulary on '{input_path}'...")
        hf_tok.train([input_path], trainer)

        # Save tokenizer model artifacts
        os.makedirs(output_dir, exist_ok=True)
        hf_tok.save(os.path.join(output_dir, "tokenizer.json"))


        # Also serialize vocab.json and merges
        with open(os.path.join(output_dir, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(hf_tok.get_vocab(), f, indent=2, ensure_ascii=False)

        elapsed = round(time.time() - t0, 2)
        stats = {
            "corpus_path": input_path,
            "target_vocab_size": vocab_size,
            "actual_vocab_size": hf_tok.get_vocab_size(),
            "special_tokens": special_tokens,
            "training_time_seconds": elapsed,
            "backend": "Rust (fast tokenizers)",
        }
        with open(os.path.join(output_dir, "tokenizer.stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        print(f"✓ Fast Rust BPE Training completed in {elapsed}s! Vocab size: {hf_tok.get_vocab_size():,}")
    except Exception as e:
        print(f"[Fallback: Python BPE] ({e}). Training with pure Python engine...")
        stats = tokenizer.train(input_path, verbose=args.verbose)
        tokenizer.save(output_dir)

    print("\n✓ Training & Model Serialization Complete!")
    print(f"Generated Artifacts in '{output_dir}':")
    print(f"  - {os.path.join(output_dir, 'tokenizer.json')}")
    print(f"  - {os.path.join(output_dir, 'vocab.json')}")
    print(f"  - {os.path.join(output_dir, 'tokenizer.stats.json')}")

    if args.stats:
        print("\n=================== Corpus & Training Statistics ===================")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print("====================================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
