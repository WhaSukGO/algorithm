# Blueberry Lab · image-registration pillar (v3, CPU-only by default).
#
# Lighter than pose-tracking: no mmdet3d, no CUDA toolkit, no nuScenes deps.
# Just PyTorch (CPU build), SimpleITK (oracle), matplotlib, pytest.
#
# Build:   make build
# Verify:  make smoke

FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    PYTHONUNBUFFERED=1

# OS deps — keep minimal.  libGL for matplotlib in headless contexts,
# git for any in-container `pip install` from VCS, curl for ckpt fetches.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates build-essential \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pinned Python deps.  CPU-only torch is ~200 MB vs ~2 GB CUDA build.
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir \
        "torch==2.4.0+cpu" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
        "numpy<2" \
        "SimpleITK==2.3.1" \
        "matplotlib==3.9.2" \
        "pytest==8.3.3" \
        "pillow==10.4.0" \
        "scipy==1.13.1"

# Repo mounts to /workspace at runtime (see docker-compose.yml).
WORKDIR /workspace
ENV PYTHONPATH=/workspace

CMD ["/bin/bash"]
