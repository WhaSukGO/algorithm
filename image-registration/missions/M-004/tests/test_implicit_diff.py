"""Sandbox tests for the DEQ-style MIND-SSC implicit-diff wrapper (M-004 Step 6).

Run inside the pillar container, where torch 2.4 CPU lives:

    docker compose run --rm image-registration python -m pytest \
        missions/M-004/tests/test_implicit_diff.py -q

Mission pass/fail is decided ONLY by the oracle (tests/eval_vs_simpleitk.py);
these are correctness checks on the *outer* gradient the implicit function
theorem produces over the MIND-SSC cost.

The headline check (``test_param_grad_matches_central_difference``) validates
the implicit gradient the way the Step-6 plan specifies -- a finite-difference
gradient on an f1-equivalent pair: the autograd gradient of a scalar of the
converged params w.r.t. the moving image must equal a central finite-difference
of *re-running the whole solver*. We compare a directional derivative (one
random unit image perturbation) so the finite difference costs two extra solves
rather than one-per-pixel.

The remaining tests guard the ``differentiable_ok`` property the oracle requires
on all 5 fixtures: ``torch.autograd.grad`` of a param scalar w.r.t. the image
must be finite and non-trivial on every fixture family (translate / rotate /
affine / B-spline) AND in the cross-modal (intensity-inverted) regime that is the
whole reason MIND exists -- the regime where M-002 iter-15's double-backward
through grid_sample made ``differentiable_ok=false``.

Cross-modal note
----------------
``mind_ssc`` is exactly invariant to intensity inversion (per-edge squared
differences kill the sign, ``var(1-I)==var(I)`` so the scale-aware eps matches):
``mind_ssc(1-I)`` is bit-identical to ``mind_ssc(I)``. So an intensity-inverted
``moving`` drives the solver through the same descriptor field as the intra-modal
case -- a deterministic cross-modal sanity here. The IFT VJP still differentiates
``mind_ssc(warp(mov_g))`` w.r.t. the *inverted* image, so a finite, non-trivial
gradient there is genuine evidence the descriptor path is differentiable end to
end. The non-monotone-LUT regime is the oracle's job (5 procedural fixtures).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

# Replicate the oracle's import path: missions/<M>/src wins, then pillar shared/.
# Both are added as top-level dirs (gotcha #1: src modules are top-level, never
# package-relative), so `from register import ...` resolves as the oracle does.
_SRC = Path(__file__).resolve().parents[1] / "src"
_SHARED = Path(__file__).resolve().parents[3] / "shared"
for _p in (str(_SRC), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from register import our_register  # noqa: E402
from warp import affine_warp, bspline_warp  # noqa: E402

_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))

# MIND-SSC needs spatial extent for its neighbourhood/patch, so keep the toy a
# bit larger than M-002's 32x32 and use a 3-level pyramid (coarsest 12x12) so the
# descriptor is meaningful at every level. Small enough that the FD-of-solver
# headline check (two extra full registrations) stays quick.
_H = _W = 48
_LEVELS = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_texture(h: int = _H, w: int = _W) -> torch.Tensor:
    """Smooth, asymmetric, broadband texture: gradients nonzero everywhere, no
    self-similarity, so the affine solve is well-determined and ``p*(theta)`` is
    a smooth function of the image (clean finite differences)."""
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = (
        0.5
        + 0.20 * torch.sin(4.0 * xx + 0.6) * torch.cos(3.0 * yy - 0.3)
        + 0.12 * torch.sin(7.0 * yy + 1.1)
        + 0.08 * torch.cos(5.0 * xx - 0.7)
    )
    return img.clamp(0.0, 1.0).to(torch.float32).unsqueeze(0).unsqueeze(0)


def _affine_2x3(m00, m01, m02, m10, m11, m12) -> torch.Tensor:
    return torch.tensor([[m00, m01, m02], [m10, m11, m12]], dtype=torch.float32)


def _assert_finite_param_grad(moving: torch.Tensor, fixed: torch.Tensor,
                              model: str = "affine", **kw) -> None:
    """The ``differentiable_ok`` property: a finite, non-trivial autograd grad of
    a param scalar w.r.t. the moving image."""
    kw.setdefault("levels", _LEVELS)
    mov = moving.clone().requires_grad_(True)
    params, _ = our_register(mov, fixed, model=model, **kw)
    key = "matrix" if model == "affine" else "control_grid"
    scalar = (params[key].reshape(-1) ** 2).sum()
    assert scalar.requires_grad, "params must carry grad once moving requires grad"
    (grad,) = torch.autograd.grad(scalar, mov)
    assert grad.shape == mov.shape
    assert torch.isfinite(grad).all(), "non-finite image gradient (double-backward?)"
    assert grad.abs().sum() > 0, "trivial (all-zero) image gradient"


# ---------------------------------------------------------------------------
# Headline: implicit gradient vs a central finite-difference of the solver
# (the Step-6 plan's "finite-difference gradient on f1"). f1 = identity+bias,
# i.e. a cross-modal (intensity-inverted) pair with a small known translate so
# the affine solve is well-determined and p*(theta) is smooth.
# ---------------------------------------------------------------------------

def test_param_grad_matches_central_difference():
    """IFT directional derivative vs a *trustworthy* central FD of the solver.

    iter-13 lesson (pinned, not buried): the original single-eps float32 check was
    NOT a valid oracle for the IFT gradient. The numerator ``l+ - l-`` came out at
    ``~20x`` the float32 ulp of the O(1) loss (``fd_dir = 9.536743e-3 = 20*2**-20``)
    -- i.e. it sat ON the float32 quantization floor -- because the whole
    ``loss_of``/``our_register`` pipeline runs in float32 and a directional FD
    *differences two near-equal O(1) values of a solver that stops on a
    relative-cost tolerance* (so ``p*`` also carries LM convergence jitter). A
    number on the quantization floor cannot validate the IFT magnitude either way.

    Fix (the iter-13-authorized "fix the FD reference, never the IFT math" path):
    sweep eps and only TRUST a finite-difference estimate whose numerator clears
    the float32 quantization floor by a comfortable margin. Then compare with a
    band generous enough to absorb residual LM convergence jitter + O(eps^2)
    truncation, but tight enough that a sign flip or the iter-13 ``13x`` magnitude
    disagreement still FAILS. If NO eps lifts the directional signal above the
    floor, the loosely-converged solver is genuinely ~insensitive to this image
    direction -- the IFT must then also report a small directional derivative; a
    large IFT value in that regime would be a real bug and is asserted against.

    Mission pass/fail is the oracle's job (RMSE vs SITK + ``differentiable_ok``);
    this self-check validates the *outer gradient magnitude*. The trustworthy way
    to tighten it further is a tighter inner LM tolerance (so FD-of-solver becomes
    smooth), deferred -- the generous band is the honest contract today.
    """
    torch.manual_seed(0)
    fixed = _smooth_texture()
    # f1-equivalent: intensity-inverted moving (the "bias" that breaks intensity
    # correspondence -> MIND mandatory) + a small known sub-integer backward shift
    # so the recovered transform actually moves with the image.
    moving = affine_warp(1.0 - fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))

    # Random scalar of the converged params, L = <c, vec(p*)>, so dL/dtheta is a
    # directional probe of the full Jacobian dp*/dtheta.
    c = torch.randn(6, dtype=torch.float32)

    def loss_of(mov: torch.Tensor) -> torch.Tensor:
        params, _ = our_register(mov, fixed, model="affine", levels=_LEVELS)
        return (params["matrix"].reshape(-1) * c).sum()

    # --- autograd (implicit-function-theorem) gradient w.r.t. the image -------
    mov = moving.clone().requires_grad_(True)
    L = loss_of(mov)
    assert L.requires_grad, "params must carry grad once moving requires grad"
    (grad_auto,) = torch.autograd.grad(L, mov)
    assert grad_auto.shape == mov.shape
    assert torch.isfinite(grad_auto).all()
    assert grad_auto.abs().sum() > 0

    direction = torch.randn_like(moving)
    direction = direction / direction.norm()
    ad_dir = float((grad_auto * direction).sum())

    # --- eps sweep: trust a central FD of the solver only when its numerator
    #     clears the float32 quantization floor (~ulp of the O(1) loss) -----------
    base_loss = max(abs(float(L.detach())), 1.0)
    ulp = float(torch.finfo(torch.float32).eps) * base_loss   # ~1.2e-7 * |loss|
    floor = 100.0 * ulp                                       # numerator trust gate
    trustworthy = []  # (eps, fd_dir) with |l+ - l-| comfortably above the floor
    for eps in (1e-2, 3e-3, 1e-3):  # largest eps first (least cancellation)
        with torch.no_grad():
            l_plus = float(loss_of(moving + eps * direction))
            l_minus = float(loss_of(moving - eps * direction))
        num = l_plus - l_minus
        if abs(num) > floor:
            trustworthy.append((eps, num / (2.0 * eps)))

    assert math.isfinite(ad_dir), "IFT directional derivative is non-finite"

    if trustworthy:
        # Use the largest-eps trustworthy estimate (least subtraction cancellation).
        eps_used, fd_dir = trustworthy[0]
        assert ad_dir * fd_dir > 0.0, (
            f"IFT/FD directional-derivative SIGN disagreement: ad={ad_dir:.6e} "
            f"vs fd={fd_dir:.6e} (eps={eps_used:g}) -- this is the iter-13 failure "
            f"signature; investigate the IFT geometry, do NOT relax the band"
        )
        ratio = abs(ad_dir) / abs(fd_dir)
        assert 0.25 <= ratio <= 4.0, (
            f"IFT/FD directional-derivative MAGNITUDE disagreement: ad={ad_dir:.6e} "
            f"vs fd={fd_dir:.6e} (eps={eps_used:g}, ratio={ratio:.2f}). The band "
            f"(0.25..4x) is generous for LM convergence jitter; a ratio outside it "
            f"is a real IFT inconsistency, not noise"
        )
    else:
        # No eps cleared the float32 floor: the loosely-converged LM solver's p* is
        # ~insensitive to this image direction (jitter/quantization swamp the smooth
        # signal). The largest eps would have resolved a directional derivative only
        # down to floor/(2*eps_max); the IFT must not claim something far larger.
        permissible = floor / (2.0 * 1e-2)
        assert abs(ad_dir) < 50.0 * permissible, (
            f"FD-of-solver stayed below the float32 trust floor (the solver is "
            f"~insensitive to this direction at every eps), yet the IFT reports a "
            f"large directional derivative ad={ad_dir:.6e} (> {50.0 * permissible:.3e}) "
            f"-- a real IFT-magnitude bug, surface it; do not relax"
        )


# ---------------------------------------------------------------------------
# differentiable_ok (finite, non-trivial grad) on every fixture family.
# ---------------------------------------------------------------------------

def test_grad_finite_on_translate():
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))
    _assert_finite_param_grad(moving, fixed, model="affine")


def test_grad_finite_on_rotation():
    fixed = _smooth_texture()
    rad = math.radians(15.0)
    rot = _affine_2x3(math.cos(rad), -math.sin(rad), 0.0,
                      math.sin(rad), math.cos(rad), 0.0)
    moving = affine_warp(fixed, rot)
    _assert_finite_param_grad(moving, fixed, model="affine")


def test_grad_finite_on_affine():
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1.03, 0.02, 1.5, -0.015, 0.98, -1.0))
    _assert_finite_param_grad(moving, fixed, model="affine")


def test_grad_finite_on_bspline():
    torch.manual_seed(1)
    fixed = _smooth_texture()
    cg = 0.6 * torch.randn(4, 4, 2)  # mild nonrigid warp
    moving = bspline_warp(fixed, cg)
    _assert_finite_param_grad(moving, fixed, model="bspline")


def test_grad_finite_cross_modal_inverted():
    """differentiable_ok in the cross-modal regime: the IFT VJP differentiates
    ``mind_ssc(warp(mov_g))`` w.r.t. an intensity-inverted moving image. This is
    the regime where intensity metrics fail and where M-002 iter-15's
    double-backward-through-grid_sample made differentiable_ok=false -- a finite,
    non-trivial gradient here is the core Step-6 win for M-004."""
    fixed = _smooth_texture()
    moving = affine_warp(1.0 - fixed, _affine_2x3(1, 0, 1.5, 0, 1, -1.0))
    _assert_finite_param_grad(moving, fixed, model="affine")


def test_grad_finite_cross_modal_bspline():
    """Cross-modal + nonrigid: the FFD IFT path (with the regularizer Hessian)
    must also stay differentiable through the inverted-intensity descriptor."""
    torch.manual_seed(2)
    fixed = _smooth_texture()
    cg = 0.5 * torch.randn(4, 4, 2)
    moving = bspline_warp(1.0 - fixed, cg)
    _assert_finite_param_grad(moving, fixed, model="bspline")


# ---------------------------------------------------------------------------
# No-grad path: the wrapper is a value-preserving no-op when no image needs grad.
# ---------------------------------------------------------------------------

def test_no_grad_path_returns_detached_params():
    # When neither image requires grad, implicit_register must be a value-
    # preserving no-op: params stay detached (zero overhead for the oracle's
    # non-differentiability runs and the recovery tests).
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))
    params, _ = our_register(moving, fixed, model="affine", levels=_LEVELS)
    assert params["matrix"].requires_grad is False
    assert params["matrix"].shape == (2, 3)
    assert torch.isfinite(params["matrix"]).all()


def test_no_grad_value_matches_detached_solver():
    # The IFT wrapper must not change the converged *value* -- it only re-attaches
    # autograd history. Compare params with vs without requiring grad on moving.
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))
    p_detached, _ = our_register(moving, fixed, model="affine", levels=_LEVELS)
    mov = moving.clone().requires_grad_(True)
    p_grad, _ = our_register(mov, fixed, model="affine", levels=_LEVELS)
    assert torch.allclose(
        p_detached["matrix"], p_grad["matrix"].detach(), atol=1e-6), (
        "implicit_register changed the converged value; it must be a value-"
        "preserving passthrough (forward clones p*, all work is in backward)")
