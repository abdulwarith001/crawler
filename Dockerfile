# ==============================================================================
# Production GPU Pre-Training Container for RunPod (Native JupyterLab Support)
# ==============================================================================
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

# Environment Configuration
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/crawler \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /workspace/crawler

# Install Python ML & Data Pipeline dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy complete project source code, models, and configurations
COPY . .

# Build-time verification
RUN python3 -c "import torch; import yaml; import tokenizers; import datasets; import llm; print('✅ PyTorch & Project Modules Verified Successfully!')"

WORKDIR /workspace

# RunPod native entrypoint starts JupyterLab on port 8888 and SSH on port 22
CMD ["/start.sh"]
