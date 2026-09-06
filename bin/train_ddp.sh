#!/usr/bin/env bash
# ==============================================================================
# 🚀 Nylon GPT Distributed Training Launcher (torchrun DDP)
# ==============================================================================
# Usage:
#   bash bin/train_ddp.sh                                  # Default: config/yaml/stage1/train.yaml
#   bash bin/train_ddp.sh config/yaml/stage1/pilot.yaml     # Custom config
# ==============================================================================
set -e

CONFIG_FILE="${1:-config/yaml/stage1/train.yaml}"

# Detect available NVIDIA GPUs
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
else
    NUM_GPUS=1
fi

if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
    NUM_GPUS=1
fi

echo "=========================================================="
echo "🚀 Launching Nylon Pre-Training Engine"
echo "   Config:    $CONFIG_FILE"
echo "   GPUs:      $NUM_GPUS"
echo "=========================================================="

if [ "$NUM_GPUS" -gt 1 ]; then
    echo "Running multi-GPU training under torchrun (--nproc_per_node=$NUM_GPUS)..."
    PYTHONPATH=. torchrun --standalone --nproc_per_node="$NUM_GPUS" cli/pretraining/train.py --config "$CONFIG_FILE" "${@:2}"
else
    echo "Running single-GPU training..."
    PYTHONPATH=. python3 cli/pretraining/train.py --config "$CONFIG_FILE" "${@:2}"
fi
