#!/usr/bin/env bash
# M-014 mission-specific install (code_plan Step 2): the FROZEN Depth-Anything-v2
# backbone, pulled in via HuggingFace `transformers` rather than a source clone.
#
# WHY transformers and not the upstream Depth-Anything-V2 repo:
#   The TTO this mission adds is a per-image differentiable correction applied to
#   the model's OUTPUT depth/disparity (a thin affine+scale field — the cheapest,
#   most defensible "scale + spatially-varying affine" lever; see CLAUDE.md). That
#   needs only forward access to the frozen prediction, NOT decoder internals — so
#   the AutoModelForDepthEstimation API is sufficient and avoids vendoring a repo +
#   its custom CUDA/timm surface (the M-006/M-007 dependency-hell path). If a later
#   step genuinely needs decoder-subspace LoRA, revisit then.
#
# Determinism (v3-C): every package is PINNED. Bumping a pin invalidates only this
# Docker layer. Versions are chosen to sit on the torch 2.3.1 + numpy<2 ABI that
# blueberry-base ships (transformers 4.44.x is the last line validated against the
# numpy 1.x ABI without forcing a numpy 2 upgrade).
#
# NO WEIGHTS ARE DOWNLOADED HERE. Build-time has no guaranteed network and weights
# are a runtime artifact: the ~100 MB Small checkpoint is pulled into the HF cache
# on first load at RUN time (env-is-baseline — a download is never a build result).
set -euo pipefail

python -m pip install --no-cache-dir \
  "transformers==4.44.2" \
  "huggingface_hub==0.24.6" \
  "safetensors==0.4.4"

echo "[install_depth_anything] transformers stack pinned & installed (weights deferred to runtime)"
