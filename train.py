#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/train.py.
"""

import sys
from cli.train import main

if __name__ == "__main__":
    sys.exit(main())
