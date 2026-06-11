#!/usr/bin/env python3
"""M-014 frozen Depth-Anything-v2 loader + backbone fingerprint (code_plan Step 2).

This is the STRONG-baseline model and, simultaneously, the frozen backbone the
mission's hard_constraint #1 protects. Two jobs:

  1. Load Depth-Anything-v2 (Small / vits by default — fits a 1x3080 with
     headroom) via HuggingFace `transformers`, put it in eval() mode, and
     `requires_grad_(False)` EVERY parameter. Nothing in this module ever moves a
     backbone weight; the TTO (a later step) optimizes a SEPARATE thin
     affine+scale field over the model's OUTPUT, so the backbone state_dict is
     untouched by construction.

  2. Compute a DETERMINISTIC sha256 over the full backbone state_dict — the
     "frozen lock" fingerprint. The oracle records this before and after TTO; if
     it changes, the run is disqualified (it would be fine-tuning, a different and
     bigger claim than "TTO on a frozen model"). Determinism: keys are sorted, and
     each tensor contributes key|dtype|shape|raw-bytes, so the same weights always
     hash to the same hex regardless of dict iteration order.

Absolute imports only — the oracle imports this by module name (it is loaded
top-level, not as a package), so a relative import would raise ImportError.

Run as a smoke test inside the container (downloads the ~100 MB checkpoint into
the HF cache on first call, then prints a one-line JSON report):

  docker compose run --rm 3d-shape python src/model/load_depth_anything.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import torch

# variant -> HuggingFace model id. Small (vits) is the pilot default; the larger
# variants are listed so a later scaling step can swap one line.
_MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}


def load_frozen_depth_anything(variant: str = "small", device: str = "cuda"):
    """Load Depth-Anything-v2 FROZEN (eval, requires_grad_=False) + its processor.

    Returns (model, processor, model_id). The model is read-only: callers run it
    under torch.no_grad() for the baseline, and the TTO never reaches inside it.
    """
    if variant not in _MODEL_IDS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(_MODEL_IDS)}")
    model_id = _MODEL_IDS[variant]

    # Imported lazily so importing this module for its fingerprint helper alone
    # does not require transformers to be present.
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return model, processor, model_id


def backbone_fingerprint(model) -> str:
    """Deterministic sha256 over the full backbone state_dict (params + buffers).

    Hash is order-independent (keys sorted) and includes dtype/shape so a no-op
    cast cannot collide. CPU + contiguous before taking bytes so device layout
    never perturbs the digest. This is the value hard_constraint #1 checks
    identical before/after TTO.
    """
    h = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state.keys()):
        tensor = state[key].detach().to("cpu").contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def predict_depth(model, processor, image, device: str = "cuda") -> torch.Tensor:
    """Frozen forward: PIL image -> predicted depth map (H, W) at the image's size.

    Returns the raw model prediction (Depth-Anything-v2 emits an affine-invariant
    inverse-depth / disparity-like field). Metric alignment is the baseline's /
    TTO's job downstream — this stays a pure frozen forward under no_grad.
    """
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    predicted = outputs.predicted_depth  # (1, h, w)
    h, w = image.size[1], image.size[0]
    predicted = torch.nn.functional.interpolate(
        predicted.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze(1)
    return predicted[0]


def _smoke(variant: str, device: str) -> dict:
    """Load, fingerprint, and run one deterministic forward for a shape/sanity report."""
    if device == "cuda" and not torch.cuda.is_available():
        return {"ok": False, "error": "cuda requested but torch.cuda.is_available() is False"}

    model, processor, model_id = load_frozen_depth_anything(variant, device)
    fingerprint = backbone_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Deterministic dummy image (constant gray) -> deterministic output shape.
    from PIL import Image

    dummy = Image.fromarray(np.full((384, 512, 3), 128, dtype=np.uint8))
    depth = predict_depth(model, processor, dummy, device)

    # Re-fingerprint after a forward pass: a pure inference must not move a weight.
    fingerprint_after = backbone_fingerprint(model)

    return {
        "ok": True,
        "variant": variant,
        "model_id": model_id,
        "device": device,
        "n_params": int(n_params),
        "n_trainable_params": int(n_trainable),  # MUST be 0 — backbone is frozen
        "backbone_sha256": fingerprint,
        "backbone_sha256_unchanged_after_forward": fingerprint == fingerprint_after,
        "dummy_output_shape": list(depth.shape),
        "dummy_output_finite": bool(torch.isfinite(depth).all().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Load + fingerprint frozen Depth-Anything-v2.")
    parser.add_argument("--variant", default="small", choices=sorted(_MODEL_IDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", action="store_true", help="emit a one-line JSON report")
    args = parser.parse_args()

    report = _smoke(args.variant, args.device)
    print(json.dumps(report))
    # Frozen-lock guarantees, asserted for a non-zero exit on violation:
    #   - the smoke ran cleanly, AND
    #   - zero trainable params (backbone fully frozen), AND
    #   - a forward pass did not perturb the fingerprint.
    ok = (
        report.get("ok")
        and report.get("n_trainable_params") == 0
        and report.get("backbone_sha256_unchanged_after_forward")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
