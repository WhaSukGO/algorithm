# syntax=docker/dockerfile:1.6
#
# Blueberry Lab standard base image — torch + CUDA, pre-built and validated.
#
# WHY THIS EXISTS (read before changing):
#   A computer-vision team does not treat "the docker build went green" as a
#   result.  Environment setup is invisible baseline infrastructure — it must
#   be PERFECT and reusable so that mission iterations are spent on research,
#   not on rediscovering a missing apt package or a torch/CUDA version clash.
#
#   M-006 burned ~15 of 19 iterations and M-007 ~14 of 22 on exactly this
#   plumbing, because each mission started from a bare `nvidia/cuda:*-devel`
#   image and pip-installed torch + compiled CUDA extensions from scratch
#   (cu121-vs-cu124 mismatches, numpy ABI breaks, --no-build-isolation,
#   libopencv-dev, ...).  That is student-level toil, not lab work.
#
# THE FIX:
#   Start from the OFFICIAL pytorch image, which ships a validated
#   torch + CUDA + cuDNN stack (this is the house default whenever a project
#   mentions torch/tensorflow).  Add the kitchen-sink system + python deps
#   once, here.  Every GPU mission then `FROM blueberry-base:latest` and the
#   entire torch-install failure surface is gone.
#
# BUILD ONCE (from repo root):
#   DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base
#
# VALIDATE (must pass before any mission relies on it):
#   docker run --rm --gpus all blueberry-base:latest python -c \
#     "import torch; print(torch.__version__, torch.version.cuda); \
#      assert torch.cuda.is_available(); \
#      assert torch.cuda.get_device_capability(0)==(8,6); \
#      print('GPU OK:', torch.cuda.get_device_name(0))"
#
# Official tag rationale: torch 2.3.1 + cu121 + cudnn8 matches what the
# DPV-SLAM / DPVO stack pins, and cu121 runs on the host's 576.80 driver.
# RTX 3080 Laptop = sm_86.
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

ENV TORCH_CUDA_ARCH_LIST=8.6 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Kitchen-sink system deps for SLAM / 3DGS / dense-mapping / classical CV.
# Assembled from the cumulative trap chains of M-006 (#6) and M-007 (#6,#7):
# wget/unzip (install scripts fetch archives), libopencv-dev (C++/cmake
# loop-closure modules), libeigen3-dev (geometry), build toolchain (CUDA ext
# compiles), GL/X libs + ffmpeg (image/video IO, headless rendering).
# `apt-get update` is retried and `--fix-missing` is set because
# archive.ubuntu.com intermittently 404s individual transitive .debs from a
# stale index snapshot (a fresh `update` re-points to a current snapshot).
# ffmpeg is deliberately NOT here — only video-IO missions need it, and it
# drags in a large transitive set (the 404 culprit was one of its deps);
# such a mission adds it in its own layer.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    for i in 1 2 3; do apt-get update && break || sleep 3; done && \
    apt-get install -y --no-install-recommends --fix-missing \
      ca-certificates wget curl git unzip tar xz-utils \
      build-essential cmake pkg-config ninja-build \
      libopencv-dev libeigen3-dev \
      libgl1-mesa-dev libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Python deps nearly every CV mission needs.  Kept lean — heavy or
# algorithm-specific packages (a SLAM repo's own requirements, custom
# CUDA-ext submodules) still install in the mission's own layer so this base
# stays broadly reusable and cache-stable.  numpy is pinned <2 because the
# torch 2.3.1 base and most current CV wheels are built against the 1.x ABI.
#
# Invoked as `python -m pip` (with an ensurepip guard) NOT bare `pip`: the
# official pytorch image ships a conda python whose bare `pip` console script
# can be absent ("No module named pip.__main__").  `python -m pip` is the
# invocation that always resolves the env's own pip.
RUN --mount=type=cache,target=/root/.cache/pip \
    (python -m pip --version || python -m ensurepip --upgrade) && \
    python -m pip install --upgrade pip && \
    python -m pip install \
      "numpy<2" scipy opencv-python-headless pillow imageio matplotlib \
      tqdm pyyaml evo

WORKDIR /workspace

