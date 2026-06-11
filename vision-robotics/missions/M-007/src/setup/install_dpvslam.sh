#!/usr/bin/env bash
# install_dpvslam.sh — build-time installer for DPV-SLAM++ (DPVO repo).
#
# Runs at `docker build` time (invoked from the Dockerfile), NOT at runtime.
# Everything it fetches (weights, ORB vocab, kornia hub weights) is baked into
# the image so the actual KITTI run (code_plan Step 3) needs no network and is
# reproducible-from-image.
#
# Counter-design to M-006 (see ../../CLAUDE.md):
#   * DPV-SLAM++ is SINGLE-PROCESS w.r.t. CUDA. Verified upstream at this SHA:
#     the only torch.multiprocessing use (image reader, DBoW retrieval, and the
#     loop-closure PGO Pool) passes ONLY .cpu()/numpy across every process
#     boundary — no live CUDA tensor is ever shared. probe_no_cuda_ipc.py
#     re-asserts this at build time as a hard gate. This is the deliberate
#     inverse of MonoGS, which shared live CUDA tensors via spawn and died on
#     the WSL2 CUDA-IPC wall.
#   * CUDA extensions (lietorch / altcorr / fastba / cuda_ba) compile with the
#     devel-base nvcc for sm_86 via TORCH_CUDA_ARCH_LIST=8.6 (set in Dockerfile
#     ENV — M-006 Trap #1a) and --no-build-isolation so the extension build sees
#     the torch we install first (M-006 Trap #5).
set -euo pipefail

# --- Pinned upstream commit (v3-C determinism; recorded in CHANGELOG) ----------
# princeton-vl/DPVO main @ 2026-05-30. The DPV-SLAM(++) loop-closure backend lives
# in this same repo (enable with `--opts LOOP_CLOSURE True`).
DPVO_SHA="${1:-859bbbfdac6c6185f345003b3c473901fcd13ace}"
DPVO_DIR=/opt/DPVO

echo "[install_dpvslam] DPVO SHA = ${DPVO_SHA}"

# --- 1. Python build prerequisites --------------------------------------------
python -m pip install --upgrade pip setuptools wheel

# --- 2. Torch FIRST (so the CUDA-extension build can import it) ----------------
# Upstream environment.yml pins pytorch=2.3.1 / pytorch-cuda=12.1. We install the
# cu121 wheels via pip; the system CUDA toolkit is 12.4 (devel base) — same major,
# so torch.utils.cpp_extension accepts the minor mismatch and nvcc 12.4 compiles
# the sm_86 kernels.
python -m pip install \
    torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121

# --- 3. torch_scatter (long_term.py imports scatter_max) -----------------------
# Prebuilt wheel matched to torch-2.3.1+cu121 to avoid a slow source compile.
python -m pip install torch_scatter \
    -f https://data.pyg.org/whl/torch-2.3.1+cu121.html

# --- 4. Remaining Python deps (upstream environment.yml, minus conda-only) ------
# opencv-python-headless (no X in the container); numpy pinned per upstream.
python -m pip install \
    numpy==1.26.4 \
    tensorboard numba tqdm einops pypose kornia plyfile evo \
    opencv-python-headless yacs

# --- 5. Clone DPVO at the pinned SHA (deterministic) ---------------------------
git clone --recursive https://github.com/princeton-vl/DPVO.git "${DPVO_DIR}"
cd "${DPVO_DIR}"
git checkout "${DPVO_SHA}"
git submodule update --init --recursive

# --- 6. Eigen 3.4.0 header-only into thirdparty (DPVO build dependency) ---------
# Follows the upstream README. Symlink `eigen` -> `eigen-3.4.0` as belt-and-
# suspenders in case setup.py references the unversioned path.
wget -q https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip -q eigen-3.4.0.zip -d thirdparty
ln -sf eigen-3.4.0 thirdparty/eigen
rm -f eigen-3.4.0.zip

# --- 7. Build DPVO CUDA extensions for sm_86 -----------------------------------
# TORCH_CUDA_ARCH_LIST=8.6 comes from the Dockerfile ENV. --no-build-isolation so
# the extension build links against the torch installed in step 2 (M-006 Trap #5).
python -m pip install --no-build-isolation .

# --- 7b. Build + install the bundled DBoW2 (M-007 Trap #8) ---------------------
# DPVO vendors DBoW2 as a TOP-LEVEL git submodule (lahavlipson/DBoW2, fetched by
# `clone --recursive` in step 5) but nothing builds it. DPRetrieval's
# CMakeLists.txt:6 does `find_package(DBoW2 REQUIRED)`, which needs
# DBoW2Config.cmake — only produced by `make install`. Build + install it here,
# BEFORE the DPRetrieval wheel (step 8). The lahavlipson/DBoW2 fork depends only
# on OpenCV (system libopencv-dev, already installed via the Dockerfile apt list
# for Trap #7; DLib is vendored in its src/), and installs DBoW2Config.cmake to
# /usr/local/lib/cmake/DBoW2/ — exactly where DPRetrieval's find_package looks.
cd "${DPVO_DIR}/DBoW2" && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" && make install && ldconfig
cd "${DPVO_DIR}"

# --- 8. Build the DBoW retrieval submodule (loop-closure backend) --------------
# Required for seq 09's loop closure — the visual oracle. DPViewer (the Pangolin
# GUI) is deliberately NOT built: there is no X display, and we render our own
# offline overlay.html in code_plan Step 5.
python -m pip install --no-build-isolation ./DPRetrieval

# --- 9. Pretrained weights (dpvo.pth) ------------------------------------------
# Only models.zip from the upstream download script — NOT TartanAir.pickle
# (training data) or movies.zip (demo clips); both are irrelevant to KITTI
# inference and would blow the 12 GB disk budget.
wget -q "https://www.dropbox.com/s/nap0u8zslspdwm4/models.zip?dl=1" -O models.zip
unzip -q -o models.zip
rm -f models.zip
test -f "${DPVO_DIR}/dpvo.pth" || { echo "[install_dpvslam] ERROR: dpvo.pth missing after models.zip"; exit 1; }

# --- 10. ORB vocabulary for DBoW loop closure ----------------------------------
# RetrievalDBOW(vocab_path="ORBvoc.txt") REQUIRES this — download_models_and_data.sh
# does NOT fetch it (a real trap for the loop-closure path). Place at the DPVO root;
# the Step-3 run wrapper passes the absolute path since runtime cwd is /workspace.
wget -q "https://raw.githubusercontent.com/UZ-SLAMLab/ORB_SLAM3/master/Vocabulary/ORBvoc.txt.tar.gz" -O ORBvoc.txt.tar.gz
tar -xzf ORBvoc.txt.tar.gz
rm -f ORBvoc.txt.tar.gz
test -f "${DPVO_DIR}/ORBvoc.txt" || { echo "[install_dpvslam] ERROR: ORBvoc.txt missing"; exit 1; }

# --- 11. Warm the kornia hub cache (DISK + LightGlue) at BUILD time -------------
# long_term.py does KF.DISK.from_pretrained("depth") and KF.LightGlue("disk"),
# which fetch weights from the kornia hub on first use. Warm them now (GPU-free,
# weights load to CPU cache) so the run is deterministic and offline.
python - <<'PYWARM'
import kornia.feature as KF
KF.DISK.from_pretrained("depth")
KF.LightGlue("disk")
print("[install_dpvslam] kornia DISK + LightGlue weights cached")
PYWARM

# --- 12. GPU-free build-time sanity import (M-006 Trap #12) ---------------------
# Confirms the env imports and the compiled CUDA extensions LOAD (dlopen) without
# initialising a CUDA context — so the image goes GREEN on a structurally sound
# build, independent of whether the build host exposed a GPU.
python - <<'PYSANITY'
import torch, torch_scatter, evo, kornia, dpretrieval  # noqa: F401
from dpvo import fastba, altcorr, lietorch              # noqa: F401  (loads compiled .so)
print("[install_dpvslam] import sanity OK — torch", torch.__version__)
PYSANITY

echo "[install_dpvslam] DONE — DPV-SLAM++ env ready at ${DPVO_DIR}"
