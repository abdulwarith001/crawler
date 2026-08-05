#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_scheduler.py.
"""

import sys
from cli.inspect_scheduler import main

if __name__ == "__main__":
    sys.exit(main())
