# ==============================================================================
# Production GPU Pre-Training Container for RunPod (Native JupyterLab Support)
# ==============================================================================
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

# Environment Configuration
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/crawler \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /opt/crawler

# Install Python ML & Data Pipeline dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy complete project source code, models, and configurations to permanent container path
COPY . .

# Initialize git repository with origin remote at build time
RUN git config --global --add safe.directory /workspace/crawler && \
    git config --global --add safe.directory /opt/crawler && \
    git init -b main && \
    git remote add origin https://github.com/abdulwarith001/crawler.git

# Build-time verification
RUN python3 -c "import torch; import yaml; import tokenizers; import datasets; import llm; print('✅ PyTorch & Project Modules Verified Successfully!')"

# Seed default /workspace/crawler directory
RUN mkdir -p /workspace && cp -r /opt/crawler /workspace/crawler

# Install container entrypoint to unconditionally launch JupyterLab on boot
COPY bin/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

WORKDIR /workspace

ENTRYPOINT ["/entrypoint.sh"]
