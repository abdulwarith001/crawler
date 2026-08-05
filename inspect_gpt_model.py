#!/usr/bin/env python3
"""
Root entrypoint wrapper for cli/inspect_gpt_model.py.
"""

import sys
from cli.inspect_gpt_model import main

if __name__ == "__main__":
    sys.exit(main())
