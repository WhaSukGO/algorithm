# Blueberry Lab · pose-tracking measurement environment.
# Pinned to the only combo that's known to land mmcv-full prebuilt wheels:
#   torch 2.1.0 + CUDA 11.8 + Python 3.10 + mmcv 2.1.0 + mmdet3d 1.4.0
#
# Build:   docker compose build
# Verify:  make smoke

FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel

# tzdata (transitive dep of ffmpeg/libgl1) prompts for a geographic region on
# stdin and hangs the build forever without this.  Set BEFORE any apt-get.
ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC

# --- OS layer ------------------------------------------------------------
# git: clone AB3DMOT-style helpers if we want.  curl/wget: ckpt fetching.
# build-essential: a few wheels still compile at install time.
# ffmpeg: nuscenes-devkit visualization (optional but cheap).
#
# The default archive.ubuntu.com mirror has flaky CDN behaviour that returns
# 404/400 on packages that DO exist (the index and the files drift out of
# sync).  We do three things to bury that:
#   1. Swap to the Korean kakao mirror (much more stable from KR + AS-PAC).
#   2. apt -o Acquire::Retries=5  so each individual fetch retries on its own.
#   3. Loud failure with `exit 1` if the install ultimately doesn't succeed
#      (the previous retry loop silently exited 0 on full failure).
RUN set -eux; \
    sed -i 's|archive.ubuntu.com|mirror.kakao.com|g; s|security.ubuntu.com|mirror.kakao.com|g' /etc/apt/sources.list; \
    install_ok=0; \
    for attempt in 1 2 3; do \
        apt-get -o Acquire::Retries=5 update \
        && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
            git curl wget ca-certificates build-essential ffmpeg \
            libgl1 libglib2.0-0 \
        && { install_ok=1; break; }; \
        echo ">>> apt attempt ${attempt} failed, sleeping 10s and retrying..."; \
        sleep 10; \
        apt-get clean; \
        rm -rf /var/lib/apt/lists/*; \
    done; \
    if [ "${install_ok}" -ne 1 ]; then echo ">>> apt install failed after 3 attempts" >&2; exit 1; fi; \
    rm -rf /var/lib/apt/lists/*

# --- Python layer --------------------------------------------------------
# Upgrade pip + install OpenMIM (the only sane way to get matching mmcv/mmdet3d).
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir openmim==0.3.9

# mmcv 2.1 has prebuilt wheels for torch 2.1 + cu118 — DO NOT let pip build from source.
RUN mim install "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html \
 && mim install "mmengine==0.10.3" \
 && mim install "mmdet==3.2.0"

# mmdet3d 1.4.0 (pinned — 1.5+ breaks BC on multiple APIs we touch).
RUN mim install "mmdet3d==1.4.0"

# nuScenes devkit + AB3DMOT-required scientific deps.
#
# Top-level pins only — scipy/shapely/scikit-learn are transitive deps that
# mmdet already installed at compatible versions; pinning them here causes
# ResolutionImpossible.  Let pip carry them through.
#
# CRITICAL: pin numpy<2 in the SAME pip transaction so that any transitive
# package pulling numpy 2.x triggers a downgrade.  torch 2.1 + mmcv 2.1 +
# matplotlib in this image were all compiled against numpy 1.x ABI and break
# with `ImportError: numpy.core.multiarray failed to import` under numpy 2.x.
RUN pip install --no-cache-dir \
        "numpy<2" \
        "nuscenes-devkit==1.1.11" \
        "filterpy==1.4.5" \
        "pyquaternion==0.9.9" \
        "tqdm==4.66.1" \
        "motmetrics==1.1.3" \
        "pandas==1.5.3"
# Why motmetrics==1.1.3 specifically: nuscenes-devkit 1.1.11 was written
# against the list-of-tuples `_indices` API.  motmetrics >=1.2 changed it to
# a dict-of-columns, which crashes MOTAccumulatorCustom with
# "Length of names must match number of levels in MultiIndex".  The official
# nuscenes-devkit setup.py constraint is `motmetrics<=1.1.3`.

# motmetrics 1.1.3 (from 2019) uses `from collections import Iterable, ...`,
# which Python 3.10 removed.  Install a sitecustomize.py that re-exports the
# moved-to-abc names back into `collections` at interpreter startup.  Every
# subsequent `python` invocation in this image picks it up automatically.
RUN python -c "import sys, pathlib; \
p = pathlib.Path(sys.prefix) / 'lib' / 'python3.10' / 'site-packages' / 'sitecustomize.py'; \
p.write_text('''import collections, collections.abc\n\
for _n in (\"Iterable\",\"Mapping\",\"MutableMapping\",\"Sequence\",\"MutableSequence\",\"Set\",\"MutableSet\",\"Callable\",\"Container\",\"Hashable\",\"Sized\"):\n\
    if not hasattr(collections, _n):\n\
        setattr(collections, _n, getattr(collections.abc, _n))\n\
'''); \
print('sitecustomize.py written to', p)"

# Verify in a FRESH python process (sitecustomize loaded at startup now).
RUN python -c "import motmetrics; print('motmetrics', motmetrics.__version__, 'OK via sitecustomize')"

# --- Workspace -----------------------------------------------------------
# Repo source mounts to /workspace at runtime (see docker-compose.yml).
WORKDIR /workspace
ENV PYTHONPATH=/workspace/algorithm/pose-tracking/src:/workspace
ENV NUSCENES_DATAROOT=/data/v1.0-mini
ENV CENTERPOINT_WEIGHTS=/weights/centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220811_031844-191a3822.pth

# Default to an interactive shell so `docker compose run pose-tracking` drops a prompt.
CMD ["/bin/bash"]
