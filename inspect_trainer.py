#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_trainer.py.
"""

import sys
from cli.inspect_trainer import main

if __name__ == "__main__":
    sys.exit(main())
