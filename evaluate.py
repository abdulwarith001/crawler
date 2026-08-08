#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/evaluate.py.
"""

import sys
from cli.evaluate import main

if __name__ == "__main__":
    sys.exit(main())
