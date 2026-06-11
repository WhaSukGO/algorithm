# M-006 sandbox Dockerfile — MonoGS on Replica office_0.
#
# CLAUDE.md Trap #4: MonoGS ships NO upstream Dockerfile (conda env only), so this
# is locally authored. It MUST be a CUDA *devel* base — the diff-gaussian-
# rasterization and simple-knn submodules compile custom CUDA kernels with nvcc at
# `pip install` time (build time), not just at runtime.
#
# CLAUDE.md Trap #1 mitigation: the arch pin TORCH_CUDA_ARCH_LIST=8.6 (RTX 3080
# Laptop = sm_86) is set as an ENV *here in the Dockerfile* and not only in
# docker-compose.yml. The compose `environment:` block applies at RUNTIME only and
# never reaches the build, so without this ENV the kernels would try to autodetect a
# GPU at build time (none visible) and fail. Setting it here lets the kernels
# cross-compile for sm_86 with no build-time GPU.
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=8.6 \
    PIP_NO_CACHE_DIR=1 \
    WANDB_MODE=disabled

# System deps: python, build toolchain for the CUDA submodules, and the GL/glib
# runtime libs open3d + opencv link against (headless).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        build-essential \
        cmake \
        ninja-build \
        python3.10 \
        python3.10-dev \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
        libegl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && python -m pip install --upgrade pip

# Pinned MonoGS commit. R-2 (research_gs_slam_viz) flagged active upstream issues,
# so we lock a SHA rather than tracking main. NOTE: this SHA is verified by the
# Step-1 build (this iteration runs `docker compose build`); if the clone fails the
# build aborts before any measurement, so a wrong SHA can never silently pass.
# Resolved from muskie82/MonoGS HEAD on 2026-05-30 (iter 4) and locked for
# reproducibility (v3-C oracle determinism — same SHA → same kernel ABI).
ARG MONOGS_COMMIT=6c9254c319d8bff5caeef65259e6bb0941a9b9f6

COPY src/setup/install_monogs.sh /tmp/install_monogs.sh
RUN bash /tmp/install_monogs.sh "${MONOGS_COMMIT}"

# The sandbox is bind-mounted at /workspace at runtime (see docker-compose.yml),
# so we do NOT COPY mission code into the image — only the third-party env lives
# in the image; mission src/ tests/ runs/ come from the mount. MonoGS itself is
# installed under /opt/MonoGS and importable on PYTHONPATH.
ENV PYTHONPATH=/opt/MonoGS:${PYTHONPATH}
WORKDIR /workspace
