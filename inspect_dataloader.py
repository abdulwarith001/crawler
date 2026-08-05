#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_dataloader.py.
"""

import sys
from cli.inspect_dataloader import main

if __name__ == "__main__":
    sys.exit(main())
