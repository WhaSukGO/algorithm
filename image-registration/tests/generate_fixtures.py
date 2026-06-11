"""Deterministic generator for the 5 standard registration fixtures.

Invoked by the pillar `Makefile` as `make data`, which expands to:

    python tests/generate_fixtures.py --out data/

Writes to ``data/<fixture_name>/{fixed.npy, moving.npy, meta.json}`` plus a
top-level ``data/MANIFEST.json`` index.  Each fixture is a (H, W) float32
image with intensities in ``[0, 1]``.

Convention:
- All fixtures: 256 x 256, float32, [0, 1].
- ``fixed`` is the reference; ``moving`` is the image to register *to* fixed.
- ``meta.json`` records the *ground-truth* transform (only used for
  ``params_l2`` reporting in the oracle; the registration algorithm is
  blind to it).
- Seed: read ``BLUEBERRY_SEED`` env (default 42); ``torch.manual_seed`` and
  ``numpy.random.seed`` both set at module import.

Fixtures (matching M-002 code_plan Step 0):
1. ``synth_translate``  -- band-limited noise, fixed -> moving shifted by
   (tx=+5.0, ty=-3.0) px.  Affine model with the corresponding 2x3 matrix.
2. ``synth_rotate15``   -- checkerboard, +15deg rotation about image center.
3. ``synth_affine``     -- textured synthetic, random near-identity 2x3.
4. ``bspline_random_2d``-- Shepp-Logan-like phantom, random 4x4 B-spline
   control-grid displacement (peak +-6 px).
5. ``brain_mri_real``   -- procedurally-generated brain-like slice (T1-ish
   tissue contrast, multiplicative bias field, ringing artifact), warped
   by an "unknown" 4x4 B-spline plus the bias field.  Named ``_real`` for
   API stability with M-002 spec; the underlying data is procedural so
   the repo has no external download dependency.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Determinism setup.  Set as early as possible.
# ---------------------------------------------------------------------------

SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
np.random.seed(SEED)
torch.manual_seed(SEED)


H = W = 256
DTYPE = torch.float32


# ---------------------------------------------------------------------------
# Warp primitives.  Kept simple and self-contained -- this script must NOT
# depend on the mission sandbox, since it runs before any of `src/` exists.
# ---------------------------------------------------------------------------

def _make_grid(h: int, w: int, device="cpu") -> torch.Tensor:
    """Identity sampling grid in [-1, 1] convention, shape (1, h, w, 2)."""
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)


def _apply_affine_2x3(img: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a 2x3 affine *in pixel space* to ``img`` of shape (1, 1, H, W).

    The matrix is interpreted as
        [x']   [m00 m01 m02] [x]
        [y'] = [m10 m11 m12] [y]
                              [1]
    where (x, y) are pixel coordinates with origin at image center.  The
    inverse map is built so that ``moving = warp(fixed, matrix)`` means
    "moving is the fixed image after the transform was applied".
    """
    _, _, h, w = img.shape
    # Center-origin pixel grid.
    ys = torch.arange(h, dtype=DTYPE) - (h - 1) / 2.0
    xs = torch.arange(w, dtype=DTYPE) - (w - 1) / 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    coords = torch.stack([gx, gy, ones], dim=-1)  # (H, W, 3)
    # Inverse-map the *output* coords to find which input pixel to sample.
    inv = _invert_affine_2x3(matrix)
    src = torch.einsum("hwc,kc->hwk", coords, inv)  # (H, W, 2)
    # Normalize to [-1, 1] for grid_sample.
    src_x = 2.0 * src[..., 0] / (w - 1)
    src_y = 2.0 * src[..., 1] / (h - 1)
    grid = torch.stack([src_x, src_y], dim=-1).unsqueeze(0)
    return F.grid_sample(img, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def _invert_affine_2x3(m: torch.Tensor) -> torch.Tensor:
    """Invert a 2x3 affine that represents y = A x + b."""
    A = m[:, :2]
    b = m[:, 2:3]
    A_inv = torch.linalg.inv(A)
    b_inv = -A_inv @ b
    return torch.cat([A_inv, b_inv], dim=1)


def _bspline_field(control_grid: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Densify a (Hc, Wc, 2) cubic B-spline control grid to (1, h, w, 2) flow.

    Uses ``F.interpolate(mode='bicubic')`` as an approximate cubic spline
    upsampler -- adequate for fixture *generation* (the oracle uses
    SimpleITK's exact spline kernel).
    """
    cg = control_grid.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 2, Hc, Wc)
    up = F.interpolate(cg, size=(h, w), mode="bicubic", align_corners=True)
    return up.squeeze(0).permute(1, 2, 0).unsqueeze(0)  # (1, h, w, 2)


def _apply_bspline(img: torch.Tensor, control_grid: torch.Tensor,
                   peak_px: float) -> torch.Tensor:
    """Apply a B-spline displacement field (pixel units, peak ``peak_px``)."""
    _, _, h, w = img.shape
    flow_px = _bspline_field(control_grid, h, w) * peak_px  # (1, h, w, 2)
    base = _make_grid(h, w)  # identity in [-1, 1]
    # Convert pixel-unit flow to [-1, 1] normalized.
    flow_norm = torch.zeros_like(flow_px)
    flow_norm[..., 0] = flow_px[..., 0] * (2.0 / (w - 1))
    flow_norm[..., 1] = flow_px[..., 1] * (2.0 / (h - 1))
    grid = base + flow_norm
    return F.grid_sample(img, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


# ---------------------------------------------------------------------------
# Image generators
# ---------------------------------------------------------------------------

_FACE_CACHE: torch.Tensor | None = None


def _face_256() -> torch.Tensor:
    """scipy.datasets.face() cropped to 768x768 then resized to 256x256.

    The classic raccoon photo — recognizable enough that registration is
    visually obvious to a human (unlike random noise or checkerboards),
    while still rich in edges/texture so the photometric Jacobian is
    well-conditioned.  Cached at module level so all three face-based
    fixtures share one load.

    Falls back to band-limited noise if `pooch` isn't installed and a
    runtime install fails (offline build).
    """
    global _FACE_CACHE
    if _FACE_CACHE is not None:
        return _FACE_CACHE.clone()

    def _from_scipy() -> "np.ndarray | None":
        # scipy.datasets.face() needs `pooch` (for the data download).  Try
        # the call once; on ANY failure (missing pooch / pooch import path
        # mismatch / network glitch), try a one-shot pip install and retry.
        try:
            from scipy.datasets import face
            return face(gray=True)
        except Exception as e_first:
            print(f"NOTE: first scipy.datasets.face() attempt failed "
                  f"({type(e_first).__name__}: {e_first}); installing pooch and "
                  f"retrying...", file=sys.stderr)
            try:
                import subprocess
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet", "pooch"],
                )
                # Drop cached scipy.datasets module so the retry picks up pooch.
                for mod in list(sys.modules):
                    if mod.startswith("scipy.datasets"):
                        del sys.modules[mod]
                from scipy.datasets import face
                return face(gray=True)
            except Exception as e_retry:
                print(f"WARN: scipy.datasets.face() retry failed "
                      f"({type(e_retry).__name__}: {e_retry}).", file=sys.stderr)
                return None

    raw = _from_scipy()
    if raw is None:
        print("WARN: scipy.datasets.face() unavailable; falling back to "
              "band-limited noise for face fixtures.", file=sys.stderr)
        _FACE_CACHE = _band_limited_noise(H, W, sigma=2.0)
        return _FACE_CACHE.clone()

    # raw is (768, 1024) uint8.  Center-crop 768x768 then resize to 256x256.
    from PIL import Image as PILImage
    img = PILImage.fromarray(raw, mode="L")
    # cols [128, 896) of width 1024 — central 768 wide.
    img = img.crop((128, 0, 128 + 768, 768))
    img = img.resize((W, H), PILImage.LANCZOS)
    arr = np.array(img).astype(np.float32) / 255.0
    _FACE_CACHE = torch.from_numpy(arr).to(DTYPE)
    return _FACE_CACHE.clone()


def _band_limited_noise(h: int, w: int, sigma: float = 2.0) -> torch.Tensor:
    """White noise smoothed with a separable Gaussian, normalized to [0, 1]."""
    n = torch.randn(1, 1, h, w, dtype=DTYPE)
    # Separable Gaussian via two 1D convs.
    radius = max(1, int(3 * sigma))
    coords = torch.arange(-radius, radius + 1, dtype=DTYPE)
    kernel = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    k1 = kernel.view(1, 1, 1, -1)
    k2 = kernel.view(1, 1, -1, 1)
    n = F.conv2d(n, k1, padding=(0, radius))
    n = F.conv2d(n, k2, padding=(radius, 0))
    n = n - n.min()
    n = n / (n.max() + 1e-12)
    return n.squeeze(0).squeeze(0)


def _checkerboard(h: int, w: int, tile: int = 16) -> torch.Tensor:
    ys = (torch.arange(h) // tile) % 2
    xs = (torch.arange(w) // tile) % 2
    board = (ys.unsqueeze(1) ^ xs.unsqueeze(0)).to(DTYPE)
    # Soften the discontinuities so gradients are well-defined.
    img = board.unsqueeze(0).unsqueeze(0)
    radius = 1
    coords = torch.arange(-radius, radius + 1, dtype=DTYPE)
    kernel = torch.exp(-(coords ** 2) / 2.0)
    kernel = kernel / kernel.sum()
    img = F.conv2d(img, kernel.view(1, 1, 1, -1), padding=(0, radius))
    img = F.conv2d(img, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    return img.squeeze(0).squeeze(0)


def _shepp_logan_like(h: int, w: int) -> torch.Tensor:
    """Coarse phantom: 4 nested ellipses with descending intensity."""
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = torch.zeros(h, w, dtype=DTYPE)
    ellipses = [
        # (cy, cx, ry, rx, intensity)
        (0.0,  0.0, 0.85, 0.65, 0.20),
        (0.0,  0.0, 0.75, 0.55, 0.40),
        (-0.1, 0.1, 0.30, 0.20, 0.80),
        (0.15, -0.2, 0.18, 0.10, 0.95),
    ]
    for cy, cx, ry, rx, inten in ellipses:
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        img = torch.where(m, torch.full_like(img, inten), img)
    return img


def _brain_like(h: int, w: int) -> torch.Tensor:
    """T1-MRI-flavored synthetic slice: skull rim + cortex + WM/GM + ventricle.

    Procedurally generated; no external download.  Mimics the qualitative
    features the M-002 spec's brain_mri_real fixture exercises (smooth
    boundaries, intensity bias field will be added on the moving side).
    """
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = torch.zeros(h, w, dtype=DTYPE)
    rr = yy ** 2 + (xx * 1.1) ** 2
    # Skull rim
    skull = (rr <= 0.90) & (rr >= 0.82)
    img = torch.where(skull, torch.full_like(img, 0.95), img)
    # Cortex (gray matter)
    cortex = (rr <= 0.78) & (rr >= 0.55)
    img = torch.where(cortex, torch.full_like(img, 0.55), img)
    # White matter
    wm = rr < 0.55
    img = torch.where(wm, torch.full_like(img, 0.78), img)
    # Lateral ventricle (lower intensity)
    v = ((yy - 0.05) ** 2 / 0.04) + ((xx + 0.08) ** 2 / 0.02) <= 1.0
    img = torch.where(v, torch.full_like(img, 0.25), img)
    v2 = ((yy - 0.05) ** 2 / 0.04) + ((xx - 0.08) ** 2 / 0.02) <= 1.0
    img = torch.where(v2, torch.full_like(img, 0.25), img)
    # Smooth slightly to avoid hard edges.
    img = img.unsqueeze(0).unsqueeze(0)
    radius = 2
    coords = torch.arange(-radius, radius + 1, dtype=DTYPE)
    kernel = torch.exp(-(coords ** 2) / 2.0)
    kernel = kernel / kernel.sum()
    img = F.conv2d(img, kernel.view(1, 1, 1, -1), padding=(0, radius))
    img = F.conv2d(img, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    return img.squeeze(0).squeeze(0)


def _bias_field(h: int, w: int, strength: float = 0.30) -> torch.Tensor:
    """Smooth multiplicative bias field in [1-strength, 1+strength]."""
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    # Two low-frequency sinusoids.
    f = 0.8 * torch.cos(1.5 * xx + 0.3) * torch.cos(1.2 * yy - 0.4)
    f = f / f.abs().max()
    return 1.0 + strength * f


# ---------------------------------------------------------------------------
# Fixture builders.  Each returns (fixed, moving, meta_dict).
# ---------------------------------------------------------------------------

def fixture_synth_translate() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    fixed = _face_256()  # raccoon -- recognizable photo
    tx, ty = 5.0, -3.0  # pixels
    matrix = torch.tensor([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=DTYPE)
    moving = _apply_affine_2x3(fixed.unsqueeze(0).unsqueeze(0), matrix).squeeze()
    meta = {
        "model": "affine",
        "sitk_transform": "translation",
        "sitk_metric": "mean_squares",
        "ground_truth": {"translation_px": [tx, ty]},
        "ground_truth_matrix_2x3": matrix.tolist(),
        "expected_our_rmse_lt": 1.0e-4,
        "notes": "Sub-pixel-clean translation on the scipy raccoon photo; "
                 "exercises bilinear-resample gradient quality.",
    }
    return fixed, moving, meta


def fixture_synth_rotate15() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    fixed = _face_256()  # raccoon -- recognizable photo
    deg = 15.0
    rad = math.radians(deg)
    matrix = torch.tensor(
        [[math.cos(rad), -math.sin(rad), 0.0],
         [math.sin(rad),  math.cos(rad), 0.0]],
        dtype=DTYPE,
    )
    moving = _apply_affine_2x3(fixed.unsqueeze(0).unsqueeze(0), matrix).squeeze()
    meta = {
        "model": "affine",
        "sitk_transform": "affine",
        "sitk_metric": "mean_squares",
        "ground_truth": {"rotation_deg": deg},
        "ground_truth_matrix_2x3": matrix.tolist(),
        "expected_our_rmse_lt": 5.0e-4,
        "notes": "15deg rotation of raccoon photo about image center; "
                 "tests pyramid convergence radius.",
    }
    return fixed, moving, meta


def fixture_synth_affine() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    fixed = _face_256()  # raccoon -- recognizable photo
    # Random near-identity affine (deterministic given seed).
    eps = 0.05 * torch.randn(2, 2, dtype=DTYPE)
    A = torch.eye(2, dtype=DTYPE) + eps
    b = 4.0 * torch.randn(2, 1, dtype=DTYPE)
    matrix = torch.cat([A, b], dim=1)
    moving = _apply_affine_2x3(fixed.unsqueeze(0).unsqueeze(0), matrix).squeeze()
    meta = {
        "model": "affine",
        "sitk_transform": "affine",
        "sitk_metric": "mean_squares",
        "ground_truth": {"description": "random near-identity 2x3"},
        "ground_truth_matrix_2x3": matrix.tolist(),
        "expected_our_rmse_lt": 5.0e-4,
        "notes": "6-DoF affine.  Random matrix is seeded for reproducibility.",
    }
    return fixed, moving, meta


def fixture_bspline_random_2d() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    fixed = _shepp_logan_like(H, W)
    # 4x4 control grid, small random displacement (peak ~6 px).
    control_grid = 0.30 * torch.randn(4, 4, 2, dtype=DTYPE)  # in [-1, 1] normalized units
    peak_px = 6.0
    moving = _apply_bspline(fixed.unsqueeze(0).unsqueeze(0),
                            control_grid, peak_px=peak_px).squeeze()
    meta = {
        "model": "bspline",
        "sitk_transform": "bspline",
        "sitk_metric": "mean_squares",
        "ground_truth": {
            "control_grid_shape": [4, 4, 2],
            "peak_px": peak_px,
        },
        "ground_truth_control_grid": control_grid.tolist(),
        "expected_our_rmse_lt": 1.0e-3,
        "notes": "Non-rigid FFD via 4x4 control grid.  Exercises bending-energy regularizer + gauge fix.",
    }
    return fixed, moving, meta


def fixture_brain_mri_real() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    fixed = _brain_like(H, W)
    # Random control grid; the registration algorithm is blind to it.
    control_grid = 0.20 * torch.randn(4, 4, 2, dtype=DTYPE)
    peak_px = 4.0
    warped = _apply_bspline(fixed.unsqueeze(0).unsqueeze(0),
                            control_grid, peak_px=peak_px).squeeze()
    # Apply multiplicative bias field on the moving side -- this is what
    # makes SSD a *bad* similarity for this fixture and forces NCC.
    bias = _bias_field(H, W, strength=0.30)
    moving = (warped * bias).clamp(0.0, 1.0)
    meta = {
        "model": "bspline",
        "sitk_transform": "bspline",
        "sitk_metric": "correlation",  # SITK NCC; matches `our` NCC choice
        "ground_truth": {
            "control_grid_shape": [4, 4, 2],
            "peak_px": peak_px,
            "bias_field_strength": 0.30,
            "note": "Procedurally generated brain-like slice + multiplicative bias.  No real MRI data shipped; the fixture's intent (intensity bias + smooth warp) is preserved.",
        },
        "ground_truth_control_grid": control_grid.tolist(),
        "expected_our_rmse_lt": 5.0e-3,
        "notes": "Intensity-bias stressor: SSD is expected to FAIL here; the algorithm must dispatch NCC (or MIND).  Pass criterion is *oracle-relative*, not absolute.",
    }
    return fixed, moving, meta


FIXTURES = [
    ("synth_translate", fixture_synth_translate),
    ("synth_rotate15", fixture_synth_rotate15),
    ("synth_affine", fixture_synth_affine),
    ("bspline_random_2d", fixture_bspline_random_2d),
    ("brain_mri_real", fixture_brain_mri_real),
]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _save_fixture(out_root: Path, name: str,
                  fixed: torch.Tensor, moving: torch.Tensor,
                  meta: dict[str, Any]) -> dict[str, str]:
    fdir = out_root / name
    fdir.mkdir(parents=True, exist_ok=True)
    fixed_path = fdir / "fixed.npy"
    moving_path = fdir / "moving.npy"
    meta_path = fdir / "meta.json"
    np.save(fixed_path, fixed.detach().cpu().numpy().astype(np.float32))
    np.save(moving_path, moving.detach().cpu().numpy().astype(np.float32))
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {
        "name": name,
        "model": meta["model"],
        "fixed": str(fixed_path.relative_to(out_root)).replace("\\", "/"),
        "moving": str(moving_path.relative_to(out_root)).replace("\\", "/"),
        "meta": str(meta_path.relative_to(out_root)).replace("\\", "/"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="output directory (default: data)")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    for name, build in FIXTURES:
        fixed, moving, meta = build()
        # Hard sanity checks -- catch silently-bad generators early.
        assert fixed.shape == (H, W) and moving.shape == (H, W), \
            f"{name}: expected ({H},{W}), got fixed={tuple(fixed.shape)}, moving={tuple(moving.shape)}"
        assert fixed.dtype == DTYPE and moving.dtype == DTYPE, \
            f"{name}: dtype must be float32"
        assert float(fixed.min()) >= 0.0 and float(fixed.max()) <= 1.0, \
            f"{name}: fixed not in [0, 1]"
        assert float(moving.min()) >= 0.0 and float(moving.max()) <= 1.0, \
            f"{name}: moving not in [0, 1]"
        entry = _save_fixture(out_root, name, fixed, moving, meta)
        manifest_entries.append(entry)
        print(f"  wrote {name}: model={meta['model']}, "
              f"expected_our_rmse_lt={meta['expected_our_rmse_lt']:.0e}")

    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "image_size": [H, W],
        "image_format": "float32 npy, shape (H, W), range [0, 1]",
        "coordinate_convention": "pixel space, origin at image center for ground-truth matrices",
        "rmse_convention": "image-intensity RMSE between warped-moving and fixed, both in [0, 1]",
        "fixtures": manifest_entries,
    }
    with (out_root / "MANIFEST.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {out_root}/MANIFEST.json ({len(manifest_entries)} fixtures)")


if __name__ == "__main__":
    main()
