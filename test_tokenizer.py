#!/usr/bin/env python3
"""
Interactive Testing Script & CLI for verifying trained Tokenizer Models.

Usage:
    # 1. Interactive REPL Mode:
    python test_tokenizer.py --model models/tokenizer

    # 2. Direct String Testing:
    python test_tokenizer.py --text "def current_user(): return NextAuth(POSTGRES_PASSWORD)"
"""

import argparse
import sys
from typing import List

from llm.tokenizer.serializer import bytes_to_unicode
from llm.tokenizer.tokenizer import Tokenizer


def test_sentence(tokenizer: Tokenizer, text: str, show_details: bool = True) -> None:
    """
    Encode input text, print token breakdown table, compute compression, and verify decoding.
    """
    print("\n" + "=" * 70)
    print(f"INPUT TEXT: {repr(text)}")
    print("=" * 70)

    # 1. Encode
    token_ids: List[int] = tokenizer.encode(text, allowed_special=True)
    
    # 2. Decode
    decoded_text: str = tokenizer.decode(token_ids, skip_special_tokens=False)

    # 3. Compression Metrics
    char_count = len(text)
    token_count = len(token_ids)
    ratio = round(char_count / max(1, token_count), 2)

    print(f"Stats      : {char_count} Characters | {token_count} Tokens | Compression Ratio: {ratio} chars/token")
    print(f"Token IDs  : {token_ids}")

    # 4. Token Breakdown Table
    if show_details:
        print("-" * 70)
        print(f"{'INDEX':<6} | {'TOKEN ID':<10} | {'TYPE':<10} | {'SUBWORD STRING':<30}")
        print("-" * 70)

        for i, tid in enumerate(token_ids):
            if tokenizer.vocab.is_special(tid):
                token_type = "SPECIAL"
                tok_str = tokenizer.vocab.get_special_token_str(tid) or ""
            else:
                token_type = "SUBWORD"
                tok_bytes = tokenizer.vocab.get_token(tid)
                tok_str = tok_bytes.decode("utf-8", errors="replace") if tok_bytes else ""
            
            # Escape newlines/tabs for display
            display_str = repr(tok_str)
            print(f"{i:<6} | {tid:<10} | {token_type:<10} | {display_str:<30}")

    print("-" * 70)
    # 5. Roundtrip Verification
    if text == decoded_text:
        print("✓ Verification SUCCESS: Decoded text matches original input 100%!")
    else:
        print("⚠ Verification MISMATCH:")
        print(f"  Original: {repr(text)}")
        print(f"  Decoded : {repr(decoded_text)}")
    print("=" * 70 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Tokenizer Inspection & Verification Tool")
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="models/tokenizer",
        help="Path to trained tokenizer model directory (default: models/tokenizer)",
    )
    parser.add_argument(
        "--text",
        "-t",
        type=str,
        default=None,
        help="Single input text string to test directly",
    )

    args = parser.parse_args()

    print(f"Loading Tokenizer from '{args.model}'...")
    try:
        tokenizer = Tokenizer.load(args.model)
        print(f"✓ Tokenizer loaded successfully! Vocab Size: {len(tokenizer.vocab):,} tokens.\n")
    except Exception as e:
        print(f"Error loading tokenizer model from '{args.model}': {e}", file=sys.stderr)
        return 1

    if args.text:
        test_sentence(tokenizer, args.text)
        return 0

    # Interactive REPL Mode
    print("=================================================================")
    print("         Interactive Tokenizer REPL (Type 'exit' to quit)        ")
    print("=================================================================")
    print("Type any code, sentence, URL, or text to see its tokenization:\n")

    while True:
        try:
            user_input = input("Tokenizer> ")
            if not user_input.strip():
                continue
            if user_input.strip().lower() in ("exit", "quit", "q"):
                print("Exiting Tokenizer REPL. Goodbye!")
                break
            test_sentence(tokenizer, user_input)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Tokenizer REPL. Goodbye!")
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
