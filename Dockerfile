# ==============================================================================
# Production GPU Pre-Training Container for RunPod / Lambda Cloud
# ==============================================================================
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# Environment Configuration
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/crawler \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /workspace/crawler

# Install Python ML & Data Pipeline dependencies + JupyterLab
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt jupyterlab

# Copy complete project source code, models, and configurations
COPY . .

# Build-time verification
RUN python3 -c "import torch; import yaml; import tokenizers; import datasets; import llm; import jupyterlab; print('✅ PyTorch, JupyterLab & Project Modules Verified Successfully!')"

EXPOSE 8888 22

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--NotebookApp.token=''", "--NotebookApp.password=''"]
