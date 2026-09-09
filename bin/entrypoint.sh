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

# Configure Git safe directory unconditionally to prevent dubious ownership errors
git config --global --add safe.directory /workspace/crawler 2>/dev/null || true
git config --global --add safe.directory /opt/crawler 2>/dev/null || true

# Auto-initialize Git repository if .git directory is missing
if [ ! -d "/workspace/crawler/.git" ]; then
  echo "🔧 Initializing git repository at /workspace/crawler..."
  cd /workspace/crawler
  git init -b main 2>/dev/null || git init
  git branch -M main 2>/dev/null || true
  git remote add origin https://github.com/abdulwarith001/crawler.git 2>/dev/null || git remote set-url origin https://github.com/abdulwarith001/crawler.git

  # Auto-detect GITHUB_TOKEN from env or .env file if available
  if [ -z "$GITHUB_TOKEN" ] && [ -f "/workspace/.env" ]; then
    export $(grep -E '^GITHUB_TOKEN=' /workspace/.env | xargs 2>/dev/null) || true
  elif [ -z "$GITHUB_TOKEN" ] && [ -f "/workspace/crawler/.env" ]; then
    export $(grep -E '^GITHUB_TOKEN=' /workspace/crawler/.env | xargs 2>/dev/null) || true
  fi

  if [ -n "$GITHUB_TOKEN" ]; then
    git remote set-url origin https://${GITHUB_TOKEN}@github.com/abdulwarith001/crawler.git
  fi

  # Attempt fetch and alignment (guarded against exit-on-error)
  if git fetch origin main --depth=50 2>/dev/null || git fetch origin 2>/dev/null; then
    git reset origin/main
    git branch --set-upstream-to=origin/main main 2>/dev/null || true
    echo "✅ Git repository initialized and aligned with origin/main."
  else
    echo "⚠️ Git fetch failed (offline or auth required); git repository initialized locally."
  fi
fi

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
