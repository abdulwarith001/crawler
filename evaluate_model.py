#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/evaluate_model.py.
"""

import sys
from cli.evaluate_model import main

if __name__ == "__main__":
    sys.exit(main())
