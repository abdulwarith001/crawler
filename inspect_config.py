#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_config.py.
"""

import sys
from cli.inspect_config import main

if __name__ == "__main__":
    sys.exit(main())
