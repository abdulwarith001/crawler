#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_attention.py.
"""

import sys
from cli.inspect_attention import main

if __name__ == "__main__":
    sys.exit(main())
