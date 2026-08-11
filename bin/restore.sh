#!/usr/bin/env bash
# ==============================================================================
# Master Restore CLI Wrapper Script
# ==============================================================================
# Downloads and restores dataset artifacts, checkpoints, tokenizer models,
# and configurations from Hugging Face Datasets with checksum verification.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"

PYTHON_BIN=".venv/bin/python"
if [ ! -f "${PYTHON_BIN}" ]; then
    PYTHON_BIN="python3"
fi

PYTHONPATH=. ${PYTHON_BIN} backup/restore.py "$@"
