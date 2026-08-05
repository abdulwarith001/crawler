#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_dataset.py.
"""

import sys
from cli.inspect_dataset import main

if __name__ == "__main__":
    sys.exit(main())
