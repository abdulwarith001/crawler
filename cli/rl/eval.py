#!/usr/bin/env python3
"""
CLI Entrypoint: Stage 4 Verifiable Reasoning RL (VRRL) Evaluator.

Usage:
    python3 -m cli.rl.eval --config config/yaml/rl/rl_eval.yaml
    python3 -m cli.rl.eval --limit 10
    python3 -m cli.rl.eval --dry_run
"""

import sys
from cli.rl.evaluate.evaluate_verifiable_rl import main

if __name__ == "__main__":
    main()
