#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_token_embedding.py.
"""

import sys
from cli.inspect_token_embedding import main

if __name__ == "__main__":
    sys.exit(main())
