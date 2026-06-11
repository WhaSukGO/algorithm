"""Sandbox recovery tests for src/register.py (M-004 code_plan Step 4).

Run inside the pillar container, where torch 2.4 CPU lives:

    docker compose run --rm image-registration python -m pytest \
        missions/M-004/tests/test_register.py -q

These verify that the coarse-to-fine MIND-SSC IC-LK / FFD driver actually
recovers synthetic transforms (the synth_translate / synth_rotate15 /
synth_affine equivalents). Mission pass/fail is still decided ONLY by the
oracle (tests/eval_vs_simpleitk.py); these are correctness smoke tests built
inline so they run the moment torch is importable, independent of `make data`.

Recovery is asserted convention-free: registration must drive the
target-vs-warped RMSE far below the un-registered RMSE. This avoids
re-deriving the backward/forward inverse-map sign convention in the test and
checks the property that actually matters -- the warp lines the structures up.

Cross-modal (T1<->T2) note
--------------------------
The MIND-SSC descriptor is *exactly* invariant to intensity inversion: for any
edge e, ((1-I)(x+p) - (1-I)(x+q))^2 == (I(x+p) - I(x+q))^2, and var(1-I) ==
var(I), so the scale-aware eps matches too -- hence mind_ssc(1 - I) is
bit-identical to mind_ssc(I). The intensity-inverted ``moving`` therefore drives
the solver through the *same* descriptor field as the intra-modal case, which
makes it a deterministic cross-modal sanity check here. The harder
non-monotone-LUT robustness (where SSD/NCC genuinely fail) is exercised at the
descriptor level in test_mind_ssc.py::test_intensity_inversion_robustness; the
end-to-end non-monotone T1<->T2 recovery is the oracle's job (5 procedural
fixtures, Step 9).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

# Replicate the oracle's import path: missions/<M>/src wins, then pillar shared/.
# Both are added as top-level dirs (gotcha #1: src modules are top-level, never
# package-relative), so `from register import ...` / `from warp import ...`
# resolve exactly as the oracle resolves them.
_SRC = Path(__file__).resolve().parents[1] / "src"
_SHARED = Path(__file__).resolve().parents[3] / "shared"
for _p in (str(_SRC), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from register import (  # noqa: E402
    our_register,
    _upscale_affine,
    _upscale_control_grid,
    _resolve_cost,
)
from warp import affine_warp, bspline_warp  # noqa: E402

_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))


def _seed():
    torch.manual_seed(_SEED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_texture(h: int = 64, w: int = 64) -> torch.Tensor:
    """Smooth, non-symmetric, broadband texture (gradients nonzero everywhere).

    Structure (not intensity) is what MIND keys on, so a broadband texture with
    no flat regions gives the descriptor signal everywhere -- the analogue of a
    brain phantom with WM/GM/CSF boundaries, at a small fast size.
    """
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = (
        0.5
        + 0.20 * torch.sin(4.0 * xx + 0.6) * torch.cos(3.0 * yy - 0.3)
        + 0.12 * torch.sin(7.0 * yy + 1.1)
    )
    img = img.clamp(0.0, 1.0)
    return img.to(torch.float32).unsqueeze(0).unsqueeze(0)


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def _interior(t: torch.Tensor, m: int = 10) -> torch.Tensor:
    """Crop a border so resample padding near edges does not pollute the RMSE."""
    return t[..., m:-m, m:-m]


def _affine_2x3(m00, m01, m02, m10, m11, m12) -> torch.Tensor:
    return torch.tensor([[m00, m01, m02], [m10, m11, m12]], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Recovery tests: registering `moving` onto `target` must collapse the RMSE.
# `target` is the same-modality reference the warp should reproduce (= `fixed`
# intra-modally; = the un-warped moving for the inverted-intensity case).
# ---------------------------------------------------------------------------

def _assert_recovers(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    target: torch.Tensor,
    *,
    model: str = "affine",
    max_after: float,
    max_ratio: float,
) -> None:
    _seed()
    before = _rmse(_interior(moving), _interior(target))
    params, warped = our_register(moving, fixed, model=model)
    after = _rmse(_interior(warped), _interior(target))
    key = "matrix" if model == "affine" else "control_grid"
    assert key in params
    assert torch.isfinite(params[key]).all()
    assert torch.isfinite(warped).all()
    assert after < max_after, f"registered RMSE {after:.2e} not below {max_after:.0e}"
    assert after < max_ratio * before, (
        f"registration did not improve enough: before={before:.2e} "
        f"after={after:.2e} (need after < {max_ratio} * before)"
    )


def test_recovers_translation_intramodal():
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 4.0, 0, 1, -3.0))
    _assert_recovers(fixed, moving, fixed, max_after=8e-3, max_ratio=0.25)


def test_recovers_affine_intramodal():
    fixed = _smooth_texture()
    # Near-identity 6-DoF affine: small shear/scale + translation.
    moving = affine_warp(fixed, _affine_2x3(1.03, 0.02, 2.5, -0.015, 0.98, -1.5))
    _assert_recovers(fixed, moving, fixed, max_after=8e-3, max_ratio=0.35)


def test_recovers_translation_crossmodal_inverted():
    """T1<->T2 sanity: intensity-inverted `moving`, geometric recovery checked.

    fixed = base ("T1"); moving = warp(1 - base, known) (a warped, intensity-
    inverted "T2"). The warp should pull `moving` back onto the inverted-but-
    identity-geometry reference ``moving_id = 1 - base`` (NOT onto `fixed`,
    whose intensities differ). Because mind_ssc(1-base) == mind_ssc(base), the
    solver sees the same descriptor field as the intra-modal translate test, so
    recovery should be just as good despite the broken intensity match.
    """
    base = _smooth_texture()
    fixed = base
    moving_id = 1.0 - base                      # inverted-intensity, identity geometry
    moving = affine_warp(moving_id, _affine_2x3(1, 0, 4.0, 0, 1, -3.0))
    # Sanity: registering raw intensities (fixed vs moving) is the cross-modal
    # regime; the target the geometry should reproduce is the same-modality
    # moving_id, not fixed.
    _assert_recovers(fixed, moving, moving_id, max_after=8e-3, max_ratio=0.25)


def test_identity_pair_is_stable():
    # Already aligned: registration must not wander far from identity.
    _seed()
    fixed = _smooth_texture()
    params, warped = our_register(fixed.clone(), fixed, model="affine")
    eye = _affine_2x3(1, 0, 0, 0, 1, 0)
    assert torch.allclose(params["matrix"], eye, atol=2e-2)
    assert _rmse(_interior(warped), _interior(fixed)) < 1e-3


# ---------------------------------------------------------------------------
# B-spline FFD path smoke (full FFD-fixture recovery is the oracle's job).
# ---------------------------------------------------------------------------

def test_bspline_path_runs_and_returns_grid():
    """The FFD driver executes end-to-end and returns a well-formed grid.

    Kept cheap (small image, few levels/iters, near-aligned pair): this asserts
    the forward-additive MIND-SSC FFD level solver is wired correctly and does
    not *increase* the misalignment, not that it nails a large deformation.
    """
    _seed()
    fixed = _smooth_texture(48, 48)
    moving = affine_warp(fixed, _affine_2x3(1, 0, 1.5, 0, 1, -1.0))
    before = _rmse(_interior(moving), _interior(fixed))
    params, warped = our_register(
        moving, fixed, model="bspline", levels=2, max_iters_per_level=12,
    )
    assert params["control_grid"].shape == (4, 4, 2)
    assert torch.isfinite(params["control_grid"]).all()
    assert torch.isfinite(warped).all()
    after = _rmse(_interior(warped), _interior(fixed))
    assert after <= before + 1e-4, (
        f"FFD made it worse: before={before:.2e} after={after:.2e}"
    )


def _ffd_known_grid(peak: float = 6.0) -> torch.Tensor:
    """A smooth 4x4 control grid (~`peak`px interior displacement, corners 0).

    The four corner control points are left at zero so the synthesized
    deformation lives in the gauge the corner-anchor pins
    (``regularizers.corner_anchor``): the recovery then tests the
    bending+anchor objective on a deformation it is *meant* to represent, not a
    global slide the anchor would (correctly) fight. The interior points get an
    asymmetric (dx, dy) pattern so the deformation is non-trivial in both
    channels. The 4x4 grid matches our solver's ``DEFAULT_FFD_GRID``, so the
    deformation is exactly representable -- making this a fair recovery test (an
    f4-equivalent), as opposed to a model-mismatch smoke.
    """
    cg = torch.zeros(4, 4, 2, dtype=torch.float32)
    cg[1, 1] = torch.tensor([peak, -0.6 * peak])
    cg[1, 2] = torch.tensor([-0.5 * peak, 0.7 * peak])
    cg[2, 1] = torch.tensor([0.4 * peak, 0.5 * peak])
    cg[2, 2] = torch.tensor([-0.7 * peak, -0.4 * peak])
    return cg


def test_recovers_bspline_ffd_deformation():
    """f4-equivalent: a real B-spline FFD (~6px peak) is RECOVERED, not just not-worsened.

    Synthesize ``moving = bspline_warp(fixed, known 4x4 grid)`` with a ~6px
    interior peak, then register ``model='bspline'`` with annealed bending
    (``lambda_bend≈1e-2``, ``bend_anneal>1`` so coarse levels smooth harder) +
    the corner-anchor gauge. Two assertions, both strictly stronger than the
    iter-8 does-not-worsen smoke:

    1. The warped result collapses the RMSE well below the unregistered
       deformation (real recovery of a representable FFD).
    2. The recovered grid's four corner control points stay near zero -- evidence
       the corner-anchor held the affine/translation gauge (a wandering global
       gauge would surface as large corner displacements).

    Thresholds are kept off the convergence margin for CPU determinism; the
    binding pass/fail on the true T1<->T2 f4/f5 fixtures is still the oracle's.
    """
    _seed()
    fixed = _smooth_texture()
    known = _ffd_known_grid(peak=6.0)
    moving = bspline_warp(fixed, known)

    before = _rmse(_interior(moving), _interior(fixed))
    params, warped = our_register(
        moving, fixed, model="bspline",
        levels=4, max_iters_per_level=40,
        lambda_bend=1e-2, bend_anneal=4.0,
    )
    after = _rmse(_interior(warped), _interior(fixed))

    assert params["control_grid"].shape == (4, 4, 2)
    assert torch.isfinite(params["control_grid"]).all()
    assert torch.isfinite(warped).all()
    # (1) Real recovery: at least halve the deformation RMSE (the smoke test only
    # required `after <= before`). A representable 4x4 FFD should do better, but
    # the 0.5x bound stays clear of the per-level convergence margin.
    assert after < 0.5 * before, (
        f"FFD did not recover the deformation: before={before:.2e} after={after:.2e}"
    )
    # (2) Corner-anchor gauge held: the four corner control points stay near zero.
    cg = params["control_grid"]
    corners = torch.stack([cg[0, 0], cg[0, -1], cg[-1, 0], cg[-1, -1]])
    assert corners.abs().max() < 1.0, f"corner-anchor gauge slipped: {corners}"


def test_bend_anneal_default_is_identity():
    """Default `bend_anneal=1.0` keeps the bending weight constant across levels.

    Guards the backward-compatibility claim: the Step-5 dispatch additions must
    not change the iters 7-9 behaviour unless annealing is explicitly requested.
    With anneal=1.0 the per-level weight `lambda_bend * 1.0**lvl == lambda_bend`
    at every level, so the FFD smoke pair lands where it did before.
    """
    _seed()
    fixed = _smooth_texture(48, 48)
    moving = affine_warp(fixed, _affine_2x3(1, 0, 1.5, 0, 1, -1.0))
    before = _rmse(_interior(moving), _interior(fixed))
    _params, warped = our_register(
        moving, fixed, model="bspline", levels=2, max_iters_per_level=12,
    )  # no bend_anneal kwarg -> DEFAULT_BEND_ANNEAL == 1.0
    after = _rmse(_interior(warped), _interior(fixed))
    assert after <= before + 1e-4


# ---------------------------------------------------------------------------
# Differentiability through the returned warp (full implicit-diff is Step 6).
# ---------------------------------------------------------------------------

def test_warp_path_is_differentiable_wrt_image():
    _seed()
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 3.0, 0, 1, 2.0))
    params, _ = our_register(moving, fixed, model="affine")
    # The recovered matrix is detached (inner solve under no_grad); the warp of a
    # grad-requiring image must still produce a finite, nonzero gradient -- the
    # image-space autograd path the oracle's differentiability probe exercises
    # today (param-space differentiability arrives with implicit-diff at Step 6).
    mov = moving.clone().requires_grad_(True)
    warped = affine_warp(mov, params["matrix"])
    loss = torch.mean((warped - fixed) ** 2)
    (grad,) = torch.autograd.grad(loss, mov)
    assert grad.shape == mov.shape
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Cross-level bookkeeping + dispatch unit checks (host-runnable logic).
# ---------------------------------------------------------------------------

def test_upscale_affine_doubles_only_translation():
    m = _affine_2x3(1.1, 0.2, 3.0, -0.1, 0.9, -4.0)
    up = _upscale_affine(m)
    assert torch.allclose(up[:, :2], m[:, :2])          # linear block unchanged
    assert torch.allclose(up[:, 2], m[:, 2] * 2.0)       # translation doubled


def test_upscale_control_grid_doubles():
    cg = torch.randn(4, 4, 2)
    assert torch.allclose(_upscale_control_grid(cg), cg * 2.0)


def test_mind_ssc_is_default_similarity():
    # 'mind_ssc' resolves to None (level solver's built-in MIND residual energy).
    assert _resolve_cost("mind_ssc", None) is None
    # An explicit cost_fn always wins over the name.
    sentinel = lambda a, b: torch.zeros(())  # noqa: E731
    assert _resolve_cost("mind_ssc", sentinel) is sentinel


def test_unknown_similarity_raises():
    try:
        _resolve_cost("ssd", None)
    except ValueError:
        return
    raise AssertionError("unknown similarity must raise, not silently fall back")


def test_rigid_not_implemented():
    fixed = _smooth_texture(32, 32)
    try:
        our_register(fixed, fixed, model="rigid")
    except NotImplementedError:
        return
    raise AssertionError("model='rigid' should raise NotImplementedError")
