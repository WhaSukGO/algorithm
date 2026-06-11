# syntax=docker/dockerfile:1.6
#
# M-014 sandbox Dockerfile — frozen Depth-Anything-v2 + a thin differentiable
# test-time optimization (TTO). Starts FROM the lab's pre-built base image
# (torch 2.3.1 + CUDA 12.1 + the common CV python stack); see
# algorithm/_base/Dockerfile. Environment is invisible baseline, not a result.
#
# STEP 1 (this iter) is PURE BASE: the preflight smoke test (src/setup/preflight.py)
# needs only torch+CUDA, which blueberry-base already ships — so the
# mission-specific install block is intentionally ABSENT for now (per the
# _template note: a pure-python step can FROM blueberry-base and skip the install).
#
# STEP 2 (this iter) adds ONLY the Depth-Anything-v2 install — a PINNED
# HuggingFace `transformers` stack (no source clone, no CUDA-kernel compile),
# pip-installed by src/setup/install_depth_anything.sh. The backbone is loaded
# FROZEN and read-only; everything is single-process (no multiprocess / CUDA-IPC,
# unlike M-006 — safe on this WSL2 host). No model WEIGHTS are baked in: the
# ~100 MB Small checkpoint is a runtime artifact pulled into the HF cache on
# first load (env-is-baseline — a download is never a build result).
#
# Build (BuildKit required):
#   DOCKER_BUILDKIT=1 docker compose build 3d-shape
# Prereq (build once if missing):
#   DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base
FROM blueberry-base:latest

# ── MISSION-SPECIFIC: pinned Depth-Anything-v2 install ───────────────────
# Only this layer is invalidated when a pin in the install script changes
# (v3-C determinism). The script lives in the sandbox so the build context
# stays inside the greenfield dir (v3-A).
WORKDIR /opt
COPY src/setup/install_depth_anything.sh ./
RUN --mount=type=cache,target=/root/.cache/pip \
    bash ./install_depth_anything.sh

# App code is bind-mounted at /workspace via docker-compose at runtime, so
# iterating on src/*.py never triggers a rebuild.
WORKDIR /workspace
