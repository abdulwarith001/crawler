#!/usr/bin/env bash
# ==============================================================================
# Master Container Entrypoint for RunPod
# ==============================================================================
# Unconditionally starts JupyterLab on port 8888 with all reverse proxy / CORS
# flags enabled, and then hands execution to RunPod's native /start.sh supervisor.
# ==============================================================================

set -e

echo "🚀 Starting JupyterLab on Port 8888 (with RunPod Reverse Proxy & CORS support)..."

# If /workspace is a newly mounted empty volume, auto-populate /workspace/crawler from /opt/crawler
if [ -d "/opt/crawler" ] && [ ! -f "/workspace/crawler/README.md" ]; then
  echo "📦 Persistent volume detected at /workspace. Seeding /workspace/crawler from container image..."
  mkdir -p /workspace/crawler
  cp -r /opt/crawler/. /workspace/crawler/
fi
mkdir -p /workspace/crawler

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
  --ServerApp.root_dir=/workspace > /workspace/jupyter.log 2>&1 &

echo "✅ JupyterLab launched in background. Executing RunPod supervisor..."

if [ -f "/start.sh" ]; then
  exec /start.sh "$@"
else
  exec "$@"
fi
