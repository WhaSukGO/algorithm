# M-007 sandbox Dockerfile — DPV-SLAM++ on KITTI Odometry seq 00 + 09.
#
# Counter-design to M-006 (read algorithm/vision-robotics/missions/M-007/CLAUDE.md):
# DPV-SLAM++ is SINGLE-PROCESS by design, so this image carries NONE of M-006's
# CUDA-IPC / ipc:host machinery — that whole trap chain is designed out.
#
# Why a CUDA *devel* base (not runtime/base): DPVO (the DPV-SLAM++ front-end) and
# its lietorch dependency compile custom CUDA extensions with `nvcc` at
# `pip install` (BUILD) time. The runtime/base images ship no nvcc, so the build
# would fail. devel = nvcc present. (This is the same lesson M-006 Trap #4 paid for.)
#
# Why TORCH_CUDA_ARCH_LIST=8.6 is an ENV *here* and not only in docker-compose.yml
# (M-006 Trap #1a, paid-for): compose `environment:` applies at RUNTIME only and
# never reaches `docker build`. The CUDA extensions compile at build time, so the
# arch pin MUST be in the Dockerfile to cross-compile for the RTX 3080 Laptop
# (sm_86). NOTE: M-007 ALSO gives the build a real GPU via compose `build.gpus: all`
# (host-first policy, spec hard-constraint #3) — so the pin + a visible build GPU
# are belt-and-suspenders; either alone would let the sm_86 kernels build.
#
# Base CUDA toolkit version: 12.4.0-devel matches the cached 12.4.0-base tag the
# iter-1 pre-flight probed (`docker run --gpus all nvidia/cuda:12.4.0-base ...`),
# so the nvcc here is 12.4. The exact torch wheel (cu118 vs cu124) is resolved in
# Step 1 against the DPV-SLAM upstream README and installed by install_dpvslam.sh.
FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=8.6 \
    PIP_NO_CACHE_DIR=1 \
    WANDB_MODE=disabled

# System deps: python + build toolchain for the CUDA extensions (lietorch/DPVO),
# and the GL/glib runtime libs opencv links against (headless). eigen3 is a DPVO
# build-time header dependency; ship it so the extension compile in Step 1 finds it.
# wget + unzip are required by install_dpvslam.sh (M-007 Trap #6, iter 6): the
# nvidia/cuda:12.4.0-devel base ships NEITHER, and the script shells out to wget
# (eigen.zip / models.zip / ORBvoc.txt.tar.gz) and unzip (eigen + models). tar and
# ca-certificates are already present below.
# libopencv-dev is required by the DPRetrieval (DBoW loop-closure) submodule
# (M-007 Trap #7, iter 8): its CMakeLists.txt:3 does find_package(OpenCV), which
# needs the SYSTEM OpenCV cmake config (OpenCVConfig.cmake). The Python
# opencv-python-headless wheel installed by install_dpvslam.sh does NOT ship the
# cmake config, so without this the dpretrieval wheel build dies with
# "Could not find a package configuration file provided by OpenCV".
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        wget \
        unzip \
        build-essential \
        cmake \
        ninja-build \
        python3.10 \
        python3.10-dev \
        python3-pip \
        libeigen3-dev \
        libopencv-dev \
        libgl1 \
        libglib2.0-0 \
        libegl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && python -m pip install --upgrade pip

# ---------------------------------------------------------------------------
# Step 1 — DPV-SLAM++ env (princeton-vl/DPVO @ pinned SHA, recorded in CHANGELOG).
# install_dpvslam.sh: clones at the SHA, installs torch 2.3.1+cu121 + torch_scatter,
# builds the lietorch/DPVO CUDA extensions and the DBoW retrieval submodule with
# --no-build-isolation (M-006 Trap #5), downloads dpvo.pth + ORBvoc.txt + warms the
# kornia DISK/LightGlue cache (all baked in for an offline, reproducible run), and
# ends with a GPU-FREE import sanity check (M-006 Trap #12). The arch pin for the
# sm_86 kernel compile comes from the TORCH_CUDA_ARCH_LIST=8.6 ENV above.
ARG DPVSLAM_COMMIT=859bbbfdac6c6185f345003b3c473901fcd13ace
COPY src/setup/install_dpvslam.sh /tmp/install_dpvslam.sh
RUN bash /tmp/install_dpvslam.sh "${DPVSLAM_COMMIT}"

# Single-process / no-CUDA-IPC GATE (spec hard_constraint #1, ../../CLAUDE.md).
# Static audit of the pinned upstream source: the image cannot go GREEN if any
# multiprocessing call site shares a live CUDA tensor across a process boundary
# (the M-006 wall) — read-only, deterministic, GPU-free.
COPY src/setup/probe_no_cuda_ipc.py /tmp/probe_no_cuda_ipc.py
RUN python /tmp/probe_no_cuda_ipc.py --dpvo-dir /opt/DPVO
# ---------------------------------------------------------------------------

# The sandbox is bind-mounted at /workspace at runtime (see docker-compose.yml), so
# mission code (src/ tests/ runs/) is NOT COPYed into the image — only the third-party
# DPV-SLAM env lives in the image; it will be installed under /opt and put on
# PYTHONPATH by install_dpvslam.sh in Step 1.
WORKDIR /workspace
