#!/usr/bin/env bash
# ==============================================================================
# Master Disposable-Server Bootstrap Script
# ==============================================================================
# Inspects a fresh server, installs system build dependencies, Node.js & npm,
# configures .venv, installs locked Python & Node packages, and verifies PyTorch GPU.
# Features live progress spinners and step execution indicators.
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

# Progress Spinner Helper Function
run_with_spinner() {
    local msg="$1"
    shift
    local delay=0.1
    local spinstr="|/-\\"
    local log_file="/tmp/bootstrap_step_$$.log"
    
    # Run command in background, capture stdout and stderr
    "$@" > "${log_file}" 2>&1 &
    local pid=$!
    
    # Hide terminal cursor if supported
    tput civis 2>/dev/null || true
    
    while kill -0 "$pid" 2>/dev/null; do
        local temp=${spinstr#?}
        printf "\r  [%c] %s... " "$spinstr" "$msg"
        spinstr=$temp${spinstr%"$temp"}
        sleep $delay
    done
    
    # Restore terminal cursor
    tput cnorm 2>/dev/null || true
    
    wait "$pid"
    local exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        printf "\r  [✔] %s... Done!                              \n" "$msg"
        rm -f "${log_file}"
        return 0
    else
        printf "\r  [✖] %s... Failed!                            \n" "$msg"
        if [ -f "${log_file}" ]; then
            echo "----------------------------------------------------------------------"
            echo "Log output from failed command:"
            cat "${log_file}"
            echo "----------------------------------------------------------------------"
            rm -f "${log_file}"
        fi
        return $exit_code
    fi
}

LEAN_MODE=false
for arg in "$@"; do
    case "$arg" in
        --lean|-l)
            LEAN_MODE=true
            shift
            ;;
    esac
done

if [ "$LEAN_MODE" = true ]; then
    echo "⚡ Lean Mode Enabled: Fast-tracking ML virtual environment and GPU verification."
fi

# 1. System Package Inspection & Installation (Linux/macOS)
if [ "$LEAN_MODE" = false ]; then
    echo -e "\n[1/6] Inspecting & Installing System Dependencies..."

    if command -v apt-get &> /dev/null; then
        echo "  System: Debian/Ubuntu Linux detected."
        SUDO=""
        if [ "$(id -u)" -ne 0 ] && command -v sudo &> /dev/null; then
            SUDO="sudo"
        fi
        run_with_spinner "Updating apt package index" ${SUDO} apt-get update -qq || true
        run_with_spinner "Installing system build packages (python3, gcc, git, curl, nodejs, npm)" \
            ${SUDO} apt-get install -y -qq build-essential python3-dev python3-pip python3-venv git curl wget pkg-config ca-certificates libssl-dev || true
    elif command -v brew &> /dev/null; then
        echo "  System: macOS Homebrew detected."
    else
        echo "  System: Package manager check complete."
    fi

    # 2. Check Node.js, npm & Install Node Packages from package.json
    echo -e "\n[2/6] Inspecting Node.js & Installing Node Packages..."
    if command -v node &> /dev/null; then
        NODE_VER=$(node -v)
        echo "  [✔] Node.js binary : node (v${NODE_VER})"
    else
        echo "  [⚠️] Node.js binary : Not detected."
    fi

    if command -v npm &> /dev/null; then
        NPM_VER=$(npm -v)
        echo "  [✔] npm binary     : npm (v${NPM_VER})"
        if [ -f "package.json" ]; then
            run_with_spinner "Installing npm packages from 'package.json'" npm install --quiet
        fi
    else
        echo "  [⚠️] npm binary     : Not detected. Skipping Node.js dependencies."
    fi
fi

# 3. Check Python Environment
echo -e "\n[3/6] Inspecting Python Environment..."
PYTHON_BIN=""
if command -v python3 &> /dev/null; then
    PYTHON_BIN="python3"
elif command -v python &> /dev/null; then
    PYTHON_BIN="python"
else
    echo "  [✖] Error: Python binary is not installed on this system."
    exit 1
fi

PY_VERSION=$(${PYTHON_BIN} -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
echo "  [✔] Python binary  : ${PYTHON_BIN} (v${PY_VERSION})"

# 4. Virtual Environment Creation & Core Tools
echo -e "\n[4/6] Setting Up Python Virtual Environment (.venv)..."
if [ ! -d ".venv" ]; then
    run_with_spinner "Creating virtual environment with system CUDA packages (.venv)" ${PYTHON_BIN} -m venv .venv --system-site-packages
else
    echo "  [✔] Existing '.venv' directory found."
fi

VENV_PYTHON="${WORKSPACE_ROOT}/.venv/bin/python"
VENV_PIP="${WORKSPACE_ROOT}/.venv/bin/pip"

if [ "$LEAN_MODE" = false ]; then
    run_with_spinner "Upgrading pip, setuptools, and wheel in .venv" ${VENV_PIP} install --upgrade pip setuptools wheel -q
fi

# 5. Install Locked Python Dependencies
echo -e "\n[5/6] Installing Locked Python Requirements..."
if [ "$LEAN_MODE" = true ]; then
    run_with_spinner "Fast-installing lightweight dependencies (pyyaml, tokenizers, datasets, etc.)" \
        ${VENV_PIP} install pyyaml tokenizers datasets "huggingface_hub[cli]" python-dotenv click tqdm pytest -q
elif [ -f "requirements.txt" ]; then
    run_with_spinner "Installing packages from 'requirements.txt'" ${VENV_PIP} install -r requirements.txt -q
else
    run_with_spinner "Installing core PyTorch ML packages" ${VENV_PIP} install torch numpy pyyaml pytest huggingface_hub -q
fi

# 6. Verify PyTorch CUDA & GPU Access & Project Imports
echo -e "\n[6/6] Verifying PyTorch Accelerator & Project Module Imports..."
${VENV_PYTHON} -c "
import sys
import torch

print('  PyTorch Version   :', torch.__version__)

cuda_avail = torch.cuda.is_available()
mps_avail = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

if cuda_avail:
    print('  CUDA Available    : YES [✔]')
    print('  GPU Device Name   :', torch.cuda.get_device_name(0))
    print('  GPU Device Count  :', torch.cuda.device_count())
    print('  CUDA Version      :', torch.version.cuda)
elif mps_avail:
    print('  MPS Acceleration  : YES (Apple Silicon) [✔]')
else:
    print('  Accelerator       : CPU ONLY (No GPU detected)')

try:
    import llm
    print('  Project Package   : Imported successfully (import llm)! [✔]')
except ImportError as e:
    print('  [✖] Project Import Error:', e)
    sys.exit(1)
"

echo -e "\n======================================================================"
echo "✅ SERVER BOOTSTRAP COMPLETE! Machine is ready for ML workloads."
echo "======================================================================\n"
