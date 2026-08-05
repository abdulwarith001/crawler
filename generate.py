#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/generate.py.
"""

import sys
from cli.generate import main

if __name__ == "__main__":
    sys.exit(main())
