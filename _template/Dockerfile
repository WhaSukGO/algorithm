# syntax=docker/dockerfile:1.6
#
# Per-mission Dockerfile template for GPU / torch missions.
#
# It starts FROM the lab's pre-built, pre-validated base image
# (`blueberry-base:latest`, see algorithm/_base/Dockerfile) which already
# ships torch 2.3.1 + CUDA 12.1 + cuDNN, the kitchen-sink system deps
# (wget/unzip/cmake/libopencv-dev/libeigen3-dev/...), and the common CV
# python packages.  So a mission Dockerfile contains ONLY the bits that are
# genuinely specific to that mission's upstream algorithm.
#
# This is the whole point: environment setup is solved infrastructure, not
# per-mission work.  If you find yourself adding a system dep here that other
# missions would also want, add it to algorithm/_base instead and rebuild the
# base — don't let the same dep get rediscovered mission by mission.
#
# Build (BuildKit required for the cache mounts):
#   DOCKER_BUILDKIT=1 docker compose build <service>
#
# Prereq: the base image exists.  Build it once with:
#   DOCKER_BUILDKIT=1 docker build -t blueberry-base:latest algorithm/_base
FROM blueberry-base:latest

# ── MISSION-SPECIFIC: pinned upstream install ────────────────────────────
# The install script lives in the sandbox at src/setup/install_<algo>.sh and
# pins the upstream commit SHA (v3-C determinism).  Bumping MISSION_PIN_SHA
# invalidates only this layer.  Use --no-build-isolation inside the script
# when installing CUDA-kernel submodules so they see the base image's torch.
#
# If the mission needs NO custom build (pure-python eval, like M-008), delete
# this whole block — blueberry-base already has numpy/scipy/opencv/evo.
ARG MISSION_PIN_SHA=unset
WORKDIR /opt
COPY src/setup/install_*.sh ./
RUN --mount=type=cache,target=/root/.cache/pip \
    bash ./install_*.sh

# App code is bind-mounted at /workspace via docker-compose at runtime, so
# iterating on src/run_*.py never triggers a rebuild.
WORKDIR /workspace
