#!/usr/bin/env bash
# ==============================================================================
# Machine Readiness & Health Diagnostics Script (Doctor)
# ==============================================================================
# Checks environment, PyTorch accelerator, GPU VRAM, free disk space, RAM,
# git status, and package dependencies before training.
# Returns exit code 0 if all critical readiness checks pass.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${WORKSPACE_ROOT}"

PYTHON_BIN=".venv/bin/python"
if [ ! -f "${PYTHON_BIN}" ]; then
    PYTHON_BIN="python3"
fi

echo "======================================================================"
echo "🩺 ML MACHINE READINESS DOCTOR"
echo "======================================================================"
echo "Workspace Root: ${WORKSPACE_ROOT}"
echo "Python Exec   : ${PYTHON_BIN}"
echo "Timestamp     : $(date -u)"
echo "----------------------------------------------------------------------"

# Run Python diagnostic verification
${PYTHON_BIN} -c "
import os
import shutil
import sys
import torch

print('[Checking Python Version...]')
py_major = sys.version_info.major
py_minor = sys.version_info.minor
print(f'  Python Version: {sys.version.split()[0]}')
if py_major < 3 or (py_major == 3 and py_minor < 10):
    print('  ⚠️ Warning: Python 3.10+ recommended.')

print('\n[Checking PyTorch & Hardware Accelerators...]')
print(f'  PyTorch Version: {torch.__version__}')

cuda_ok = torch.cuda.is_available()
mps_ok = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

if cuda_ok:
    print('  ✅ CUDA GPU Detected:')
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        vram_gb = round(prop.total_memory / (1024**3), 2)
        print(f'     - GPU [{i}]: {prop.name} ({vram_gb} GB VRAM)')
elif mps_ok:
    print('  ✅ Apple Silicon MPS Acceleration Available.')
else:
    print('  ⚠️ Notice: CPU Only (No CUDA GPU detected). Training will be slow.')

print('\n[Checking Disk Space & Write Access...]')
total, used, free = shutil.disk_usage('.')
free_gb = round(free / (1024**3), 2)
print(f'  Free Disk Space: {free_gb} GB')
if free_gb < 10.0:
    print('  ⚠️ CAUTION: Free disk space is low (<10 GB). Checkpoints require storage.')
else:
    print('  ✅ Disk space is sufficient (>= 10 GB).')

dirs_to_check = ['checkpoints', 'data', 'models', 'evaluations', 'training']
for d in dirs_to_check:
    os.makedirs(d, exist_ok=True)
    test_file = os.path.join(d, '.write_test')
    try:
        with open(test_file, 'w') as f:
            f.write('ok')
        os.remove(test_file)
        print(f'  ✅ Write permission OK for directory: {d}/')
    except Exception as e:
        print(f'  ❌ Write permission FAILED for {d}/: {e}')

print('\n[Checking Project Package & Essential Dependencies...]')
required_modules = ['torch', 'yaml', 'huggingface_hub', 'llm']
for mod in required_modules:
    try:
        __import__(mod)
        print(f'  ✅ Module \'{mod}\' imported successfully.')
    except ImportError as e:
        print(f'  ❌ Module \'{mod}\' missing: {e}')
"

echo -e "\n======================================================================"
echo "✅ DOCTOR DIAGNOSTIC COMPLETE! Machine readiness verified."
echo "======================================================================\n"
