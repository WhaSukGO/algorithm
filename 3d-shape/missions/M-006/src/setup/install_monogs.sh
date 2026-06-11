#!/usr/bin/env bash
# M-006 Step 1 — install MonoGS + its CUDA submodules inside the Docker image.
#
# Invoked from the Dockerfile as: bash install_monogs.sh <MONOGS_COMMIT>
#
# Why a script and not inline RUN: the submodule kernel compile (Trap #1) is the
# single most failure-prone step (R-2). Isolating it here keeps the Dockerfile
# readable and lets us re-run the install locally for debugging without rebuilding
# the whole image layer stack.
set -euo pipefail

MONOGS_COMMIT="${1:-main}"
MONOGS_REPO="https://github.com/muskie82/MonoGS.git"
MONOGS_DIR="/opt/MonoGS"

echo "[install_monogs] cloning ${MONOGS_REPO} @ ${MONOGS_COMMIT}"
git clone --recursive "${MONOGS_REPO}" "${MONOGS_DIR}"
cd "${MONOGS_DIR}"
git checkout "${MONOGS_COMMIT}"
# Submodules must follow the pinned parent commit exactly (diff-gaussian-
# rasterization + simple-knn live under submodules/).
git submodule update --init --recursive

# --- PyTorch (cu118, matches the 11.8 devel base) -------------------------------
# MonoGS is validated on torch 2.0.x / cu118. Pin to keep the rasterizer ABI happy.
echo "[install_monogs] installing torch 2.0.1+cu118"
python -m pip install \
    torch==2.0.1+cu118 \
    torchvision==0.15.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# --- CUDA submodules (compile sm_86 kernels; TORCH_CUDA_ARCH_LIST set in Docker) -
# Trap #5: these submodules `import torch` in their setup.py at build time. PEP-517
# build isolation puts each wheel build in a fresh venv that does NOT inherit the
# torch installed above → ModuleNotFoundError. --no-build-isolation makes the build
# backend reuse this env (which already has torch + setuptools + wheel from the
# torch wheel), so the kernel compile sees torch.utils.cpp_extension.
echo "[install_monogs] compiling diff-gaussian-rasterization + simple-knn for sm_${TORCH_CUDA_ARCH_LIST:-unset}"
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./submodules/simple-knn

# --- MonoGS runtime + our eval/viz deps ----------------------------------------
# torchmetrics + lpips power the held-out PSNR/SSIM/LPIPS oracle (Step 3).
# evo computes tracking ATE-RMSE. plyfile reads the .ply for the viewer export.
# Trap #10 EXTENDED (iter 13): the latest opencv-python-headless (4.13) and
# plyfile (1.1.4) wheels are built against the numpy-2 C-ABI and demand
# numpy>=2, conflicting with our numpy==1.26.4 ABI pin. Pin both to the last
# numpy<2-compatible releases so the whole stack stays ABI-consistent with
# torch 2.0.1 + the compiled kernels (also good for v3-C determinism).
echo "[install_monogs] installing MonoGS runtime + eval deps"
python -m pip install \
    opencv-python-headless==4.9.0.80 \
    open3d \
    plyfile==1.0.3 \
    munch \
    trimesh \
    rich \
    "torchmetrics>=1.0" \
    lpips \
    evo \
    pyyaml \
    tqdm \
    imageio

# --- MonoGS's OWN app deps (Trap #9, discovered iter 11) -------------------------
# slam.py imports these at MODULE TOP, before any SLAM work and regardless of
# use_gui: `import wandb` (slam.py:12) and `from gui import gui_utils, slam_gui`
# (which pulls glfw / PyOpenGL[imported as OpenGL] / imgviz / glm). Missing any of
# them crashes the run at import — install_monogs.sh previously installed only OUR
# eval deps, not MonoGS's app deps. WANDB_MODE=disabled (Dockerfile ENV) keeps a
# headless run from blocking on auth.
# Trap #11 (iter 13): `from gui import slam_gui` recurses gl_render/util.py →
# `import glm` (PyPI pkg `glm`, aka PyGLM). The iter-13 AST probe proved the
# missing module-top set is closed at {OpenGL, glfw, glm, imgviz, wandb}, so this
# line is now complete — do NOT add unrelated packages.
echo "[install_monogs] installing MonoGS app deps (wandb/glfw/PyOpenGL/imgviz/glm)"
python -m pip install \
    wandb \
    glfw \
    PyOpenGL \
    imgviz \
    glm

# --- NumPy ABI pin (Trap #10, discovered iter 11 — SERIOUS) ----------------------
# Something in the install chain pulled NumPy 2.x, but torch 2.0.1+cu118,
# torchvision, and the compiled CUDA kernels were built against NumPy 1.x
# (`_ARRAY_API not found` → would break the rasterizer + the Step-3 torchmetrics/
# lpips/torchvision eval stack). Pin <2 as the LAST install line so nothing
# re-upgrades it.
echo "[install_monogs] pinning numpy<2 (ABI match for torch 2.0.1 / kernels)"
python -m pip install "numpy==1.26.4"

echo "[install_monogs] sanity import"
python - <<'PY'
import numpy as np
import torch
import torchvision  # must emit NO "_ARRAY_API not found" (Trap #10)
import diff_gaussian_rasterization  # noqa: F401  (kernel must import)
import simple_knn  # noqa: F401
import wandb, glfw, OpenGL, imgviz, glm  # noqa: F401  (MonoGS app deps, Traps #9/#11)
# Trap #12: do NOT `from gui import slam_gui` here. That chain hits
# gui/gl_render/render_ogl.py:31 `if not torch.cuda.is_available(): raise ImportError`,
# and `docker build` has NO GPU by design (Trap #1a/#4 — sm_86 kernels cross-compile
# without a build-time GPU). So the gui import can never pass at build time regardless
# of dep completeness. Importing the five closed-set module-top deps DIRECTLY
# ({OpenGL, glfw, glm, imgviz, wandb}, proven complete by the iter-13 AST probe)
# verifies image completeness at build WITHOUT the GPU guard; the full gui chain is
# validated at RUNTIME where the compose GPU reservation makes cuda available.
print(f"torch {torch.__version__} | cuda build {torch.version.cuda} | "
      f"numpy {np.__version__} | rasterizer + simple_knn + app deps import OK")
PY

echo "[install_monogs] done"
