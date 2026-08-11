#!/usr/bin/env bash
# ==============================================================================
# Master Disposable-Server Bootstrap Script
# ==============================================================================
# Inspects a fresh server, installs system build dependencies, configures .venv,
# installs locked Python packages, and verifies PyTorch CUDA / GPU acceleration.
# Idempotent: Safe to run multiple times.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"

echo "======================================================================"
echo "🚀 DISPOSABLE SERVER ENVIRONMENT BOOTSTRAP"
echo "======================================================================"
echo "Workspace Root: ${WORKSPACE_ROOT}"
echo "Timestamp     : $(date -u)"

# 1. System Package Inspection & Installation (Linux/macOS)
echo -e "\n[1/6] Inspecting System Dependencies..."

if command -v apt-get &> /dev/null; then
    echo "Detected Debian/Ubuntu Linux system. Installing required system build packages..."
    sudo apt-get update -qq || true
    sudo apt-get install -y -qq build-essential python3-dev python3-pip python3-venv git curl wget pkg-config ca-certificates libssl-dev || true
elif command -v brew &> /dev/null; then
    echo "Detected macOS Homebrew system."
else
    echo "Package manager check complete."
fi

# 2. Check Node.js and npm
echo -e "\n[2/6] Inspecting Node.js & npm..."
if command -v node &> /dev/null; then
    NODE_VER=$(node -v)
    echo "Node.js version: ${NODE_VER}"
else
    echo "⚠️ Node.js not detected. Skipping Node.js dependent workers."
fi

if command -v npm &> /dev/null; then
    NPM_VER=$(npm -v)
    echo "npm version    : ${NPM_VER}"
fi

# 3. Check Python version
echo -e "\n[3/6] Inspecting Python Environment..."
PYTHON_BIN=""
if command -v python3 &> /dev/null; then
    PYTHON_BIN="python3"
elif command -v python &> /dev/null; then
    PYTHON_BIN="python"
else
    echo "❌ Error: Python is not installed on this system."
    exit 1
fi

PY_VERSION=$(${PYTHON_BIN} -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
echo "Python binary : ${PYTHON_BIN} (v${PY_VERSION})"

# 4. Virtual Environment Creation
echo -e "\n[4/6] Setting Up Python Virtual Environment (.venv)..."
if [ ! -d ".venv" ]; then
    echo "Creating new virtual environment at '.venv'..."
    ${PYTHON_BIN} -m venv .venv
else
    echo "Existing '.venv' directory found."
fi

VENV_PYTHON="${WORKSPACE_ROOT}/.venv/bin/python"
VENV_PIP="${WORKSPACE_ROOT}/.venv/bin/pip"

${VENV_PIP} install --upgrade pip setuptools wheel -q

# 5. Install Dependencies
echo -e "\n[5/6] Installing Locked Requirements..."
if [ -f "requirements.txt" ]; then
    echo "Installing from 'requirements.txt'..."
    ${VENV_PIP} install -r requirements.txt -q
else
    echo "⚠️ 'requirements.txt' not found. Installing core packages..."
    ${VENV_PIP} install torch numpy pyyaml pytest huggingface_hub -q
fi

# 6. Verify PyTorch CUDA & GPU Access & Project Imports
echo -e "\n[6/6] Verifying PyTorch Accelerator & Project Module Imports..."
${VENV_PYTHON} -c "
import sys
import torch

print('PyTorch Version   :', torch.__version__)

cuda_avail = torch.cuda.is_available()
mps_avail = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

if cuda_avail:
    print('CUDA Available    : YES')
    print('GPU Device Name   :', torch.cuda.get_device_name(0))
    print('GPU Device Count  :', torch.cuda.device_count())
    print('CUDA Version      :', torch.version.cuda)
elif mps_avail:
    print('MPS Acceleration  : YES (Apple Silicon)')
else:
    print('Accelerator       : CPU ONLY (No GPU detected)')

try:
    import llm
    print('Project Package   : Imported successfully (import llm)!')
except ImportError as e:
    print('❌ Project Import Error:', e)
    sys.exit(1)
"

echo -e "\n======================================================================"
echo "✅ SERVER BOOTSTRAP COMPLETE! Machine is ready for ML workloads."
echo "======================================================================\n"
