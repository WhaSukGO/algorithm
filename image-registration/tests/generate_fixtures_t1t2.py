"""Deterministic generator for the 5 standard M-004 T1<->T2 fixtures.

This is the multi-modal counterpart of ``tests/generate_fixtures.py`` (the
single-modality M-002 generator).  Where M-002's fixtures differ only
geometrically, these differ *both* geometrically AND photometrically: the
``fixed`` image is a synthetic **T1** brain slice and the ``moving`` image is
a **T2** slice of the SAME phantom geometry (white-matter / gray-matter / CSF
intensities are inverted between the two LUTs), plus the fixture's geometric
warp and an optional multiplicative bias field.

Because WM/CSF intensities invert between T1 and T2, SSD and NCC are *bad*
similarities here -- this is exactly the regime MIND-SSC (M-004's metric)
exists for.

Invocation (M-004 runs this directly via ``docker compose run`` in Step 9 --
the pillar ``Makefile``'s ``make data`` target still points at the M-002
generator and is NOT modified, per greenfield discipline):

    python tests/generate_fixtures_t1t2.py --out data/

Layout written (Step 0 of lab/missions/M-004.json):

    data/m004/<fixture>/t1.npy     # fixed   (T1, the reference)
    data/m004/<fixture>/t2.npy     # moving  (T2, warped [+ bias])
    data/m004/<fixture>/meta.json  # ground-truth transform + oracle config
    data/MANIFEST.json             # index the oracle reads (see DEVIATION)

DEVIATION from M-004.json Step 0 literal text (logged in mission CHANGELOG):
Step 0 asked for ``data/m004/MANIFEST.json``.  The pillar oracle is invoked
``--data data/`` (Makefile ``make eval``/``eval-with-viz``, which is outside
this mission's writable sandbox and must not change), so it reads
``data/MANIFEST.json``.  We therefore write the index at ``data/MANIFEST.json``
with per-entry paths relative to ``data/`` (e.g. ``m004/f1/t1.npy``); the
fixture *files* still live under ``data/m004/`` exactly as the spec intends.
The oracle's ``_load_pair`` joins ``data_root / entry["fixed"]`` so this
resolves correctly under ``--data data/``.

Each image is a (H, W) float32 array in [0, 1].

Convention:
- ``fixed`` (t1.npy) is the reference (identity geometry).
- ``moving`` (t2.npy) is the T2 LUT of the same phantom, warped by the
  fixture's geometric transform and (f1/f5) multiplied by a smooth bias field.
- ``meta.json`` records the *ground-truth* transform actually applied to
  synthesize ``moving`` (used only for ``params_l2`` reporting in the oracle;
  the registration algorithm is blind to it).
- Geometric synthesis uses ``shared/warp.py`` directly, so the resampling
  convention (``align_corners=True``, backward/sampling map, center-origin
  pixel coords) is byte-identical to the production warp the solver inverts.
  This is the M-004 hard constraint "align_corners=True must match
  shared/warp.py" satisfied by construction.
- Seed: read ``BLUEBERRY_SEED`` env (default 42); ``torch.manual_seed`` and
  ``numpy.random.seed`` both set at module import.

Fixtures (matching M-004 code_plan Step 0):
1. ``f1_identity_bias``   -- identity geometry, T2 + multiplicative bias only.
2. ``f2_translate``       -- + translation (tx=+5, ty=-3) px.
3. ``f3_rotate15``        -- + 15deg rotation about image center.
4. ``f4_bspline``         -- + cubic B-spline FFD, peak ~6 px (4x4 control grid).
5. ``f5_bias_bspline``    -- + bias field AND B-spline FFD (the hardest case).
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
# Import the SHARED warp primitives (Step 0 requirement: "Reuse shared/warp.py
# for synthesis warps").  shared/ is the pillar's extracted stable-helper
# directory -- always present, NOT the mission sandbox -- so importing it here
# is allowed and is what guarantees align_corners parity with production.
# ---------------------------------------------------------------------------

PILLAR_ROOT = Path(__file__).resolve().parents[1]  # algorithm/image-registration/
_SHARED_DIR = PILLAR_ROOT / "shared"
if str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from warp import affine_warp, bspline_warp, ALIGN_CORNERS  # noqa: E402


# ---------------------------------------------------------------------------
# Determinism setup.  Set as early as possible.
# ---------------------------------------------------------------------------

SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
np.random.seed(SEED)
torch.manual_seed(SEED)


H = W = 256
DTYPE = torch.float32

# Tissue intensity look-up tables.  WM and CSF *invert* between T1 and T2 --
# the defining feature of multi-modal MRI registration and the reason SSD/NCC
# fail here.  GM (gray matter) is a near-fixed point (~0.55 in both), which is
# physically realistic and makes the inversion the dominant cross-modal cue.
LUT_T1 = {"bg": 0.0, "skull": 0.30, "gm": 0.55, "wm": 0.85, "csf": 0.15}
LUT_T2 = {"bg": 0.0, "skull": 0.25, "gm": 0.55, "wm": 0.30, "csf": 0.90}


# ---------------------------------------------------------------------------
# Phantom geometry (shared by T1 and T2 -- only the LUT differs).
# ---------------------------------------------------------------------------

def _ellipse(yy: torch.Tensor, xx: torch.Tensor,
             cy: float, cx: float, ry: float, rx: float) -> torch.Tensor:
    """Boolean mask of the filled ellipse, in normalized [-1,1] coords."""
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def _phantom_masks(h: int, w: int) -> dict[str, torch.Tensor]:
    """Concentric-ellipsoid brain phantom: skull rim, GM cortex, WM core, CSF.

    Returns a dict of boolean (h, w) masks with disjoint coverage after the
    priority assignment in :func:`_assemble`.  Geometry is deterministic
    (no RNG) so T1 and T2 share pixel-perfect structure.
    """
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    brain = _ellipse(yy, xx, 0.0, 0.0, 0.85, 0.72)
    skull_outer = _ellipse(yy, xx, 0.0, 0.0, 0.93, 0.81)
    wm = _ellipse(yy, xx, -0.02, 0.0, 0.55, 0.46)
    # Two lateral ventricles (CSF) sitting inside the WM core.
    vent_l = _ellipse(yy, xx, 0.05, -0.12, 0.20, 0.085)
    vent_r = _ellipse(yy, xx, 0.05, 0.12, 0.20, 0.085)
    return {
        "brain": brain,
        "skull": skull_outer & ~brain,
        "wm": wm,
        "csf": vent_l | vent_r,
    }


def _assemble(masks: dict[str, torch.Tensor], lut: dict[str, float]) -> torch.Tensor:
    """Paint a (H, W) image from the phantom masks under one intensity LUT.

    Priority (later overrides earlier): bg -> skull -> GM (whole brain) ->
    WM core -> CSF ventricles.  A light separable Gaussian smooth softens the
    tissue boundaries so the photometric Jacobian (and gradcheck) is
    well-defined -- hard step edges give zero/undefined gradients almost
    everywhere, which is the wrong stressor for a *differentiable* registrar.
    """
    img = torch.full((H, W), lut["bg"], dtype=DTYPE)
    img = torch.where(masks["skull"], torch.full_like(img, lut["skull"]), img)
    img = torch.where(masks["brain"], torch.full_like(img, lut["gm"]), img)
    img = torch.where(masks["wm"], torch.full_like(img, lut["wm"]), img)
    img = torch.where(masks["csf"], torch.full_like(img, lut["csf"]), img)
    return _smooth(img, radius=2)


def _smooth(img: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Separable Gaussian blur on a (H, W) image; returns (H, W)."""
    x = img.unsqueeze(0).unsqueeze(0)
    coords = torch.arange(-radius, radius + 1, dtype=DTYPE)
    kernel = torch.exp(-(coords ** 2) / 2.0)
    kernel = kernel / kernel.sum()
    x = F.conv2d(x, kernel.view(1, 1, 1, -1), padding=(0, radius))
    x = F.conv2d(x, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    return x.squeeze(0).squeeze(0)


def _bias_field(h: int, w: int, strength: float = 0.30) -> torch.Tensor:
    """Smooth multiplicative bias field in ~[1-strength, 1+strength].

    Two low-frequency cosines -- mimics MRI coil-sensitivity intensity
    inhomogeneity.  This is the photometric stressor that, on top of the
    T1/T2 LUT inversion, makes f1 and f5 the cross-modal worst cases.
    """
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    f = 0.8 * torch.cos(1.5 * xx + 0.3) * torch.cos(1.2 * yy - 0.4)
    f = f / f.abs().max()
    return 1.0 + strength * f


def _to_chw(img: torch.Tensor) -> torch.Tensor:
    """(H, W) -> (1, 1, H, W) for the shared warp functions."""
    return img.unsqueeze(0).unsqueeze(0)


def _random_control_grid(hc: int, wc: int, peak_px: float) -> torch.Tensor:
    """(hc, wc, 2) cubic B-spline control grid in PIXEL displacements.

    Scaled so the largest control displacement is exactly ``peak_px``.  The
    outer ring is left nonzero (matching M-002's bspline fixture) -- the shared
    ``bspline_warp`` samples with ``padding_mode='border'`` so edge warps are
    well-defined, and the FFD regularizer / corner-anchor (Step 5) is what the
    solver uses to resolve the null-space, not the fixture.
    """
    cg = torch.randn(hc, wc, 2, dtype=DTYPE)
    cg = cg / cg.abs().max().clamp(min=1e-6) * peak_px
    return cg


# ---------------------------------------------------------------------------
# Fixture builders.  Each returns (t1_fixed, t2_moving, meta_dict).
#
# fixed  = T1 LUT of the reference (identity) geometry.
# moving = T2 LUT of the reference geometry, warped by the fixture transform
#          (and, for f1/f5, multiplied by the bias field).
#
# The matrices below are the BACKWARD (sampling) maps consumed directly by
# shared.warp.affine_warp: warped(x) = moving(matrix @ [x, y, 1]).  See
# shared/warp.py SEMANTICS; the oracle reconciles the inverse for params_l2.
# Pass/fail is intensity RMSE, which is convention-free.
# ---------------------------------------------------------------------------

def _modality_block(extra: dict[str, Any]) -> dict[str, Any]:
    """Common modality/oracle metadata merged into every fixture's meta."""
    base = {
        "modality_fixed": "T1",
        "modality_moving": "T2",
        "lut_t1": LUT_T1,
        "lut_t2": LUT_T2,
        "align_corners": ALIGN_CORNERS,
        # Oracle config (Step 8 teaches eval_vs_simpleitk.py the 'mattes_mi'
        # metric for these T1<->T2 fixtures; until then an interim eval will
        # report 'unsupported metric' on the SITK side -- expected, see
        # mission CHANGELOG).
        "sitk_metric": "mattes_mi",
        "similarity": "mind_ssc",
        "rmse_floor_note": (
            "Absolute RMSE has a large modality floor: warped(T2) vs T1 differ "
            "photometrically even at perfect geometric alignment (WM/CSF "
            "intensities invert). Both our method and SITK share this floor; "
            "the M-004 gate is RELATIVE (our_max <= 1.15*oracle_max + 1e-3)."
        ),
    }
    base.update(extra)
    return base


def fixture_f1_identity_bias() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    masks = _phantom_masks(H, W)
    t1 = _assemble(masks, LUT_T1)
    t2 = _assemble(masks, LUT_T2)
    bias = _bias_field(H, W, strength=0.30)
    moving = (t2 * bias).clamp(0.0, 1.0)
    meta = _modality_block({
        "model": "affine",
        "sitk_transform": "affine",
        "ground_truth": {"geometry": "identity", "bias_field_strength": 0.30},
        "ground_truth_matrix_2x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "expected_relative_pass": True,
        "notes": "Identity geometry; pure cross-modal + bias photometric test. "
                 "Recovered transform should be ~identity.",
    })
    return t1, moving, meta


def fixture_f2_translate() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    masks = _phantom_masks(H, W)
    t1 = _assemble(masks, LUT_T1)
    t2 = _assemble(masks, LUT_T2)
    tx, ty = 5.0, -3.0  # pixels
    matrix = torch.tensor([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=DTYPE)
    moving = affine_warp(_to_chw(t2), matrix).squeeze().clamp(0.0, 1.0)
    meta = _modality_block({
        "model": "affine",
        "sitk_transform": "affine",
        "ground_truth": {"translation_px": [tx, ty]},
        "ground_truth_matrix_2x3": matrix.tolist(),
        "expected_relative_pass": True,
        "notes": "Cross-modal + (5,-3)px translation; exercises sub-pixel "
                 "bilinear-resample gradient quality under MIND-SSC.",
    })
    return t1, moving, meta


def fixture_f3_rotate15() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    masks = _phantom_masks(H, W)
    t1 = _assemble(masks, LUT_T1)
    t2 = _assemble(masks, LUT_T2)
    deg = 15.0
    rad = math.radians(deg)
    matrix = torch.tensor(
        [[math.cos(rad), -math.sin(rad), 0.0],
         [math.sin(rad),  math.cos(rad), 0.0]],
        dtype=DTYPE,
    )
    moving = affine_warp(_to_chw(t2), matrix).squeeze().clamp(0.0, 1.0)
    meta = _modality_block({
        "model": "affine",
        "sitk_transform": "affine",
        "ground_truth": {"rotation_deg": deg},
        "ground_truth_matrix_2x3": matrix.tolist(),
        "expected_relative_pass": True,
        "notes": "Cross-modal + 15deg rotation about center; tests pyramid "
                 "convergence radius of the MIND-SSC IC-LK solver.",
    })
    return t1, moving, meta


def fixture_f4_bspline() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    masks = _phantom_masks(H, W)
    t1 = _assemble(masks, LUT_T1)
    t2 = _assemble(masks, LUT_T2)
    peak_px = 6.0
    control_grid = _random_control_grid(4, 4, peak_px)
    moving = bspline_warp(_to_chw(t2), control_grid).squeeze().clamp(0.0, 1.0)
    meta = _modality_block({
        "model": "bspline",
        "sitk_transform": "bspline",
        "ground_truth": {"control_grid_shape": [4, 4, 2], "peak_px": peak_px},
        "ground_truth_control_grid": control_grid.tolist(),
        "expected_relative_pass": True,
        "notes": "Cross-modal + cubic B-spline FFD (peak ~6px). Exercises "
                 "bending-energy regularizer + corner-anchor gauge fix.",
    })
    return t1, moving, meta


def fixture_f5_bias_bspline() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    masks = _phantom_masks(H, W)
    t1 = _assemble(masks, LUT_T1)
    t2 = _assemble(masks, LUT_T2)
    peak_px = 6.0
    control_grid = _random_control_grid(4, 4, peak_px)
    warped = bspline_warp(_to_chw(t2), control_grid).squeeze()
    bias = _bias_field(H, W, strength=0.30)
    moving = (warped * bias).clamp(0.0, 1.0)
    meta = _modality_block({
        "model": "bspline",
        "sitk_transform": "bspline",
        "ground_truth": {
            "control_grid_shape": [4, 4, 2],
            "peak_px": peak_px,
            "bias_field_strength": 0.30,
        },
        "ground_truth_control_grid": control_grid.tolist(),
        "expected_relative_pass": True,
        "notes": "Hardest fixture: cross-modal + bias field + B-spline FFD "
                 "simultaneously. The full-stress MIND-SSC + FFD case.",
    })
    return t1, moving, meta


FIXTURES = [
    ("f1_identity_bias", fixture_f1_identity_bias),
    ("f2_translate", fixture_f2_translate),
    ("f3_rotate15", fixture_f3_rotate15),
    ("f4_bspline", fixture_f4_bspline),
    ("f5_bias_bspline", fixture_f5_bias_bspline),
]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _save_fixture(out_root: Path, name: str,
                  t1: torch.Tensor, t2: torch.Tensor,
                  meta: dict[str, Any]) -> dict[str, str]:
    """Write t1/t2/meta under ``<out_root>/m004/<name>/`` and return a MANIFEST
    entry with paths *relative to out_root* (the oracle's ``--data`` root)."""
    fdir = out_root / "m004" / name
    fdir.mkdir(parents=True, exist_ok=True)
    t1_path = fdir / "t1.npy"
    t2_path = fdir / "t2.npy"
    meta_path = fdir / "meta.json"
    np.save(t1_path, t1.detach().cpu().numpy().astype(np.float32))
    np.save(t2_path, t2.detach().cpu().numpy().astype(np.float32))
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    rel = lambda p: str(p.relative_to(out_root)).replace("\\", "/")  # noqa: E731
    return {
        "name": name,
        "model": meta["model"],
        "fixed": rel(t1_path),    # T1 reference
        "moving": rel(t2_path),   # T2, warped [+ bias]
        "meta": rel(meta_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="output root (default: data)")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    for name, build in FIXTURES:
        t1, t2, meta = build()
        # Hard sanity checks -- catch silently-bad generators early.
        assert t1.shape == (H, W) and t2.shape == (H, W), \
            f"{name}: expected ({H},{W}), got t1={tuple(t1.shape)}, t2={tuple(t2.shape)}"
        assert t1.dtype == DTYPE and t2.dtype == DTYPE, \
            f"{name}: dtype must be float32"
        assert float(t1.min()) >= 0.0 and float(t1.max()) <= 1.0, \
            f"{name}: t1 not in [0, 1]"
        assert float(t2.min()) >= 0.0 and float(t2.max()) <= 1.0, \
            f"{name}: t2 not in [0, 1]"
        entry = _save_fixture(out_root, name, t1, t2, meta)
        manifest_entries.append(entry)
        print(f"  wrote m004/{name}: model={meta['model']}, "
              f"sitk_metric={meta['sitk_metric']}")

    manifest = {
        "schema_version": 1,
        "mission": "M-004",
        "seed": SEED,
        "image_size": [H, W],
        "image_format": "float32 npy, shape (H, W), range [0, 1]",
        "modality": "T1 (fixed) <-> T2 (moving); WM/CSF intensities inverted",
        "coordinate_convention": "center-origin pixel space; backward/sampling "
                                 "map matching shared/warp.py (align_corners=True)",
        "rmse_convention": "image-intensity RMSE between warped-moving (T2) and "
                           "fixed (T1); RELATIVE gate (see fixture meta "
                           "rmse_floor_note)",
        "fixtures": manifest_entries,
    }
    with (out_root / "MANIFEST.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {out_root}/MANIFEST.json ({len(manifest_entries)} M-004 fixtures)")


if __name__ == "__main__":
    main()
