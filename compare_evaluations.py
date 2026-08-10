#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/compare_evaluations.py.
"""

import sys
from cli.compare_evaluations import main

if __name__ == "__main__":
    sys.exit(main())
