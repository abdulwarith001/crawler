#!/usr/bin/env python3
"""
Root-level entrypoint wrapper for the Model Inspector CLI.

Usage:
    python inspect_model.py --checkpoint checkpoints/best_checkpoint_tiny.pt
    python inspect_model.py    # auto-discovers best checkpoint
    python inspect_model.py --json
"""

import sys
from cli.inspect_model import main

if __name__ == "__main__":
    sys.exit(main())
