#!/usr/bin/env python3
"""
Top-level Stage 3 DPO Evaluation Benchmark CLI.
Forwarding to cli.dpo.train.evaluate_dpo.
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cli.dpo.train.evaluate_dpo import main

if __name__ == "__main__":
    main()
