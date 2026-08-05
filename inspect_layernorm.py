#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_layernorm.py.
"""

import sys
from cli.inspect_layernorm import main

if __name__ == "__main__":
    sys.exit(main())
