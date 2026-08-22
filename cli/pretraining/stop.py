#!/usr/bin/env python3
"""
CLI tool to request a graceful shutdown of active pretraining runs without sending OS signals.
Creates a stop flag file ('training/STOP' or specified checkpoint directory) that the trainer detects
at the nearest optimizer step boundary.
"""

import argparse
import os
import sys
import time

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    parser = argparse.ArgumentParser(
        description="Gracefully stop an active GPT pre-training job at the next optimizer step."
    )
    parser.add_argument(
        "--stop-file",
        "-f",
        type=str,
        default="training/STOP",
        help="Path to stop trigger file (default: 'training/STOP')",
    )
    parser.add_argument(
        "--wait",
        "-w",
        action="store_true",
        help="Wait until the training process acknowledges and consumes the stop signal",
    )
    args = parser.parse_args()

    stop_path = os.path.abspath(args.stop_file)
    os.makedirs(os.path.dirname(stop_path), exist_ok=True)

    # Write stop file
    with open(stop_path, "w") as f:
        f.write(f"STOP_REQUESTED_AT={time.time()}\n")

    print(f"\n🛑 [Stop Signal Created] Graceful stop requested via '{args.stop_file}'.")
    print(f"👉 The trainer will complete the active optimizer step, save an emergency checkpoint, and exit cleanly with code 0.\n")

    if args.wait:
        print("⏳ Waiting for training process to acknowledge and remove stop file...")
        while os.path.exists(stop_path):
            time.sleep(1)
        print("✅ Training process acknowledged stop request and completed graceful shutdown.\n")


if __name__ == "__main__":
    main()
