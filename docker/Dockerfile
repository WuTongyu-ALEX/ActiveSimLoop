# ==============================================================================
# ActiveSimLoop: Cross-Platform Reproducible CUDA 12.8 Container (Blackwell Ready)
# Supports NVIDIA RTX 50-series (sm_120) & RTX 30/40/A100/H100 GPUs with Headless EGL
# ==============================================================================
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# 1. System dependencies for Python 3.10, Headless OpenGL/EGL offscreen rendering & FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3.10-venv \
        python3-pip \
        build-essential \
        git \
        curl \
        ffmpeg \
        libegl1 \
        libgl1 \
        libglvnd0 \
        libglx0 \
        libgles2 \
        libosmesa6-dev \
        libglfw3 \
        libglew-dev \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/pip3 /usr/local/bin/pip

WORKDIR /workspace/ActiveSimLoop

# 2. Install CUDA 12.8 (cu128) PyTorch first (strictly required for Blackwell sm_120)
COPY configs/pip_constraints.txt /workspace/ActiveSimLoop/configs/pip_constraints.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.11.0+cu128 \
        torchvision==0.26.0+cu128

# 3. Install robotics simulation & vision dependencies under strict cu128 constraints
COPY requirements.txt /workspace/ActiveSimLoop/requirements.txt
RUN python -m pip install \
        -r /workspace/ActiveSimLoop/requirements.txt \
        -c /workspace/ActiveSimLoop/configs/pip_constraints.txt

# 4. Copy project source tree
COPY . /workspace/ActiveSimLoop

# Default command runs Phase 1 physics snapshot verification; override to run full benchmark:
#   docker run --gpus all -v $(pwd)/results:/workspace/ActiveSimLoop/results activesimloop \
#       python eval/run_benchmark.py --episodes 40 --workers 8
CMD ["python", "eval/verify_phase1.py"]
