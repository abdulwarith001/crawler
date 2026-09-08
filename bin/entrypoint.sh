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

# Auto-restore binary datasets, models, and checkpoints from Hugging Face if missing
if [ "${AUTO_RESTORE:-1}" = "1" ]; then
  if [ ! -f "/workspace/crawler/data/shards/stage1/corpus_manifest.json" ]; then
    echo "📥 Fresh pod detected: Auto-restoring binary_data, models, and checkpoints from cloud..."
    cd /workspace/crawler

    # Auto-detect HF token from environment, persistent volume .env, or Hugging Face cache
    if [ -z "$HF_TOKEN" ] && [ -f "/workspace/.env" ]; then
      export $(grep -E '^HF_TOKEN=' /workspace/.env | xargs)
    elif [ -z "$HF_TOKEN" ] && [ -f "/workspace/crawler/.env" ]; then
      export $(grep -E '^HF_TOKEN=' /workspace/crawler/.env | xargs)
    elif [ -z "$HF_TOKEN" ] && [ -f "/root/.cache/huggingface/token" ]; then
      export HF_TOKEN=$(cat /root/.cache/huggingface/token)
    fi

    nohup python3 backup/restore.py --only binary_data models checkpoints > /workspace/crawler/auto_restore.log 2>&1 &
    echo "🚀 Auto-restore launched in background (tail /workspace/crawler/auto_restore.log to view progress)."
  else
    echo "✅ Existing dataset shards detected. Skipping auto-restore."
  fi
fi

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
