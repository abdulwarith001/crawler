#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/encode_corpus.py.
"""

import sys
from cli.encode_corpus import main

if __name__ == "__main__":
    sys.exit(main())
