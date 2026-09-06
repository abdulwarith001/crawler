#!/usr/bin/env bash
# ==============================================================================
# RunPod JupyterLab Start / Restart Helper
# ==============================================================================
# Usage on RunPod (if repo is cloned):
#   ./bin/start_jupyter.sh
#
# Raw One-Liner (if repo is NOT cloned yet, paste directly into SSH/terminal):
#   nohup jupyter lab --allow-root --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.token='' --ServerApp.password='' --ServerApp.allow_origin='*' --ServerApp.root_dir=/workspace > /workspace/jupyter.log 2>&1 &
# ==============================================================================

set -e

# Ensure root directory exists so Jupyter doesn't exit
ROOT_DIR="${1:-/workspace}"
mkdir -p "$ROOT_DIR"

echo "🚀 Starting JupyterLab on Port 8888 (Root: $ROOT_DIR)..."

# Kill any existing zombie jupyter process on port 8888
pkill -f "jupyter-lab" || true

nohup jupyter lab \
  --ip=0.0.0.0 \
  --port=8888 \
  --no-browser \
  --allow-root \
  --ServerApp.allow_origin='*' \
  --ServerApp.allow_remote_access=True \
  --ServerApp.disable_check_xsrf=True \
  --ServerApp.token='' \
  --ServerApp.password='' \
  --ServerApp.root_dir="$ROOT_DIR" \
  > /workspace/jupyter.log 2>&1 &

sleep 2

if pgrep -f "jupyter-lab" > /dev/null; then
  echo "✅ JupyterLab is running successfully on port 8888!"
  echo "🌐 Access via RunPod: Port 8888 -> JupyterLab"
else
  echo "❌ JupyterLab failed to start. Check logs with: cat /workspace/jupyter.log"
fi
