# syntax=docker/dockerfile:1.6
#
# M-013 mission image — is the differentiable-pose beat robust to a STRONG
# baseline? (MAGSAC++ on MegaDepth-1500, A2). BYTE-IDENTICAL to M-011's image
# by design: the ONLY mission change is the baseline solver family
# (cv2.RANSAC -> cv2.USAC_MAGSAC), which is a runtime-code change, not an
# image change. We keep the same FROZEN matcher pin so any fresh-container
# re-match would reproduce M-011's matches bit-for-bit (we actually REUSE
# M-011's cached matches, so the matcher is never re-run here — kept only for
# provenance/reproducibility).
#
# Env is baseline (pillar rule + [[feedback-env-is-baseline]]): FROM the
# pre-validated lab base (torch 2.3.1 + CUDA 12.1 + cuDNN + CV system deps);
# add ONLY the frozen SuperPoint + LightGlue matcher (cvg/LightGlue). Pure-pip
# on stock wheels — NO custom CUDA kernels, NO build-time GPU (build.gpus is
# rejected by this host's compose, see pillar CLAUDE.md M-007 Trap #5).
#
# NOTE: the M-013 science path (MAGSAC++ baseline + diff-IRLS + pose_auc on
# reused matches) is CPU-only. This image is only needed if a fresh container
# is wanted; otherwise reuse blueberry-m011-pose:latest.
#
# Build (BuildKit required for the pip cache mount):
#   DOCKER_BUILDKIT=1 docker compose build vision-robotics
#
# Prereq: blueberry-base:latest exists (build once with
#   DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base ).
FROM blueberry-base:latest

# ── MISSION-SPECIFIC: pinned FROZEN matcher (v3-C determinism) ────────────
# cvg/LightGlue pinned to the SAME commit as M-011 (apples-to-apples: identical
# frozen SuperPoint+LightGlue matcher). LightGlue bundles the SuperPoint
# extractor, so this single install yields the whole frozen matcher.
ARG LIGHTGLUE_SHA=eb42fee2d71449efb0aa5c10549752b5d75384d8
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-build-isolation \
      "git+https://github.com/cvg/LightGlue.git@${LIGHTGLUE_SHA}"

# App code is bind-mounted at /workspace via docker-compose at runtime, so
# iterating on src/*.py and tests/*.py never triggers a rebuild.
WORKDIR /workspace
