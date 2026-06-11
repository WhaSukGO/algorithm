# syntax=docker/dockerfile:1.6
#
# M-012 mission image — generalization test of M-011's differentiable robust
# two-view pose refinement on ScanNet-1500.
#
# This is a GENERALIZATION test (Rung-4 attempt): the engine, matcher and
# hyperparameters are IDENTICAL to M-011 — only the dataset changes
# (ScanNet-1500 instead of MegaDepth-1500). The frozen matcher install MUST be
# byte-identical to M-011 (same FROZEN SuperPoint+LightGlue pin) or it is no
# longer apples-to-apples and the experiment is invalid.
#
# Env is baseline (pillar rule + [[feedback-env-is-baseline]]): start FROM the
# pre-validated lab base (torch 2.3.1 + CUDA 12.1 + cuDNN + CV system deps) and
# add ONLY the FROZEN pretrained SuperPoint + LightGlue matcher (cvg/LightGlue).
# It is pure-pip on stock wheels — NO custom CUDA kernels, NO build-time GPU
# (build.gpus is rejected by this host's compose, see pillar CLAUDE.md M-007
# Trap #5).
#
# Build (BuildKit required for the pip cache mount):
#   DOCKER_BUILDKIT=1 docker compose build vision-robotics
#
# Prereq: blueberry-base:latest exists (build once with
#   DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base ).
FROM blueberry-base:latest

# ── MISSION-SPECIFIC: pinned FROZEN matcher (v3-C determinism) ────────────
# cvg/LightGlue pinned to the SAME commit as M-011 — the generalization test
# requires the IDENTICAL frozen matcher (no re-tuning, apples-to-apples).
# LightGlue bundles the SuperPoint extractor, so this single install yields the
# whole frozen matcher. Bumping the SHA would invalidate the comparison.
ARG LIGHTGLUE_SHA=eb42fee2d71449efb0aa5c10549752b5d75384d8
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-build-isolation \
      "git+https://github.com/cvg/LightGlue.git@${LIGHTGLUE_SHA}"

# App code is bind-mounted at /workspace via docker-compose at runtime, so
# iterating on src/*.py and tests/*.py never triggers a rebuild.
WORKDIR /workspace
