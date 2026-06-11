"""Sandbox tests for the DEQ-style implicit-diff wrapper (M-005 code_plan Step 4).

Run inside the pillar container, where torch 2.4 CPU lives:

    docker compose run --rm image-registration python -m pytest \
        missions/M-005/tests/test_implicit_diff.py -q

Mission pass/fail is decided ONLY by the oracle (tests/eval_vs_simpleitk.py);
these are correctness checks on the *outer* gradient the implicit function
theorem (src/implicit_diff.py) produces over the mono-modal SSD cost.

M-005 ships the **B-spline FFD path only** (all 3 fixtures are model='bspline')
and is **mono-modal** (T1<->T1, same subject + scanner), so unlike M-004 there
is no affine driver and no intensity-inversion / cross-modal regime to probe.
The residual the implicit-diff differentiates is the raw-intensity SSD residual
``warp(moving; p) - fixed`` (register._bspline_residual), exactly M-002's.

Two kinds of check
------------------
1. ``test_param_grad_matches_central_difference`` -- the Step-4 plan's
   "finite-difference gradient" headline. It validates the IFT directional
   derivative against a central finite-difference of *re-running the whole
   solver*. As M-004 iter-13 established, the trustworthy FD reference is a
   SMALL, smooth, well-determined synthetic pair: a directional FD of the
   loosely-converged LM solver on the real 256x256 f1 sits on the float32
   quantization floor (the solver stops on a relative-cost tolerance, so p*
   carries convergence jitter), and a number on the floor cannot validate the
   IFT magnitude either way. So the headline uses a 48x48 smooth texture warped
   by a known B-spline grid; the real f1 is exercised by check (2).
2. ``test_grad_finite_on_real_f1`` (+ synthetic bspline) -- the
   ``differentiable_ok`` property the oracle requires: ``torch.autograd.grad``
   of a param scalar w.r.t. the REAL f1 moving image must be finite and
   non-trivial. This is the property M-002 iter-15's double-backward-through-
   grid_sample violated (``differentiable_ok=false``); a finite, non-trivial
   gradient on the actual mission data is the core Step-4 win.

The import path mirrors the oracle: missions/M-005/src wins, then pillar
shared/, both added as top-level dirs (pillar trap #1 -- absolute imports, no
parent package).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Replicate the oracle's import path: missions/<M>/src wins, then pillar shared/.
_SRC = Path(__file__).resolve().parents[1] / "src"
_SHARED = Path(__file__).resolve().parents[3] / "shared"
_DATA = Path(__file__).resolve().parents[3] / "data" / "m005"
for _p in (str(_SRC), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from register import our_register  # noqa: E402
from warp import bspline_warp  # noqa: E402

_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))

# Small, smooth toy for the FD-of-solver headline: a 3-level pyramid (coarsest
# 12x12) keeps the B-spline solve well-determined and p*(theta) a smooth function
# of the image, while the two extra full registrations the central FD costs stay
# quick.
_H = _W = 48
_LEVELS = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_texture(h: int = _H, w: int = _W) -> torch.Tensor:
    """Smooth, asymmetric, broadband texture: gradients nonzero everywhere, no
    self-similarity, so the FFD solve is well-determined and ``p*(theta)`` is a
    smooth function of the image (clean finite differences)."""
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


def _load_fixture(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a (fixed, moving) pair as (1,1,256,256) float32 tensors in [0,1]."""
    fixed = np.load(os.path.join(_DATA, name, "fixed.npy"))
    moving = np.load(os.path.join(_DATA, name, "moving.npy"))
    fixed_t = torch.from_numpy(fixed).to(torch.float32).unsqueeze(0).unsqueeze(0)
    moving_t = torch.from_numpy(moving).to(torch.float32).unsqueeze(0).unsqueeze(0)
    return fixed_t, moving_t


def _assert_finite_param_grad(moving: torch.Tensor, fixed: torch.Tensor,
                              **kw) -> None:
    """The ``differentiable_ok`` property: a finite, non-trivial autograd grad of
    a B-spline control-grid scalar w.r.t. the moving image."""
    mov = moving.clone().requires_grad_(True)
    params, _ = our_register(mov, fixed, model="bspline", similarity="ssd", **kw)
    scalar = (params["control_grid"].reshape(-1) ** 2).sum()
    assert scalar.requires_grad, "params must carry grad once moving requires grad"
    (grad,) = torch.autograd.grad(scalar, mov)
    assert grad.shape == mov.shape
    assert torch.isfinite(grad).all(), "non-finite image gradient (double-backward?)"
    assert grad.abs().sum() > 0, "trivial (all-zero) image gradient"


# ---------------------------------------------------------------------------
# Headline: implicit gradient vs a central finite-difference of the solver
# (the Step-4 plan's "finite-difference gradient"). Small smooth synthetic pair
# so the FFD solve is well-determined and p*(theta) is smooth -- the trustworthy
# FD reference M-004 iter-13 established (real f1 FD sits on the float32 floor).
# ---------------------------------------------------------------------------

def test_param_grad_matches_central_difference():
    """IFT directional derivative vs a *trustworthy* central FD of the solver.

    M-004 iter-13 lesson (pinned, not buried): a single-eps float32 FD of the
    loosely-converged solver is NOT a valid oracle for the IFT gradient -- the
    numerator ``l+ - l-`` lands ON the float32 quantization floor of the O(1)
    loss because the whole ``loss_of``/``our_register`` pipeline runs in float32
    and differences two near-equal O(1) values of a solver that stops on a
    relative-cost tolerance (so p* carries LM convergence jitter).

    Fix (the iter-13-authorized "fix the FD reference, never the IFT math" path):
    sweep eps and only TRUST a finite-difference estimate whose numerator clears
    the float32 quantization floor by a comfortable margin. Then compare with a
    band generous enough to absorb residual LM jitter + O(eps^2) truncation, but
    tight enough that a sign flip or a gross magnitude disagreement still FAILS.
    If NO eps lifts the directional signal above the floor, the solver is
    genuinely ~insensitive to this image direction -- the IFT must then also
    report a small directional derivative; a large IFT value there is a real bug.
    """
    torch.manual_seed(0)
    fixed = _smooth_texture()
    # Mono-modal toy: moving is the SAME texture deformed by a small known
    # B-spline grid (no intensity inversion -- T1<->T1 intensity correspondence
    # holds), so the recovered transform actually moves with the image.
    cg_true = 0.6 * torch.randn(4, 4, 2)
    moving = bspline_warp(fixed, cg_true)

    # Random scalar of the converged params, L = <c, vec(p*)>, a directional probe
    # of the full Jacobian dp*/dtheta (n = 2*4*4 = 32 FFD params).
    c = torch.randn(32, dtype=torch.float32)

    def loss_of(mov: torch.Tensor) -> torch.Tensor:
        params, _ = our_register(mov, fixed, model="bspline", levels=_LEVELS)
        return (params["control_grid"].reshape(-1) * c).sum()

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
    #     clears the float32 quantization floor (~ulp of the O(1) loss) ----------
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
            f"vs fd={fd_dir:.6e} (eps={eps_used:g}) -- investigate the IFT "
            f"geometry, do NOT relax the band"
        )
        ratio = abs(ad_dir) / abs(fd_dir)
        assert 0.25 <= ratio <= 4.0, (
            f"IFT/FD directional-derivative MAGNITUDE disagreement: ad={ad_dir:.6e} "
            f"vs fd={fd_dir:.6e} (eps={eps_used:g}, ratio={ratio:.2f}). The band "
            f"(0.25..4x) is generous for LM convergence jitter; a ratio outside it "
            f"is a real IFT inconsistency, not noise"
        )
    else:
        # No eps cleared the float32 floor: the loosely-converged LM solver's p*
        # is ~insensitive to this image direction. The largest eps would have
        # resolved a directional derivative only down to floor/(2*eps_max); the
        # IFT must not claim something far larger.
        permissible = floor / (2.0 * 1e-2)
        assert abs(ad_dir) < 50.0 * permissible, (
            f"FD-of-solver stayed below the float32 trust floor (solver "
            f"~insensitive to this direction at every eps), yet the IFT reports a "
            f"large directional derivative ad={ad_dir:.6e} (> {50.0 * permissible:.3e}) "
            f"-- a real IFT-magnitude bug, surface it; do not relax"
        )


# ---------------------------------------------------------------------------
# differentiable_ok (finite, non-trivial grad) on the REAL f1 fixture + a
# synthetic B-spline pair. This is the oracle's hard requirement, exercised on
# the actual mission data -- the regime M-002 iter-15's double-backward broke.
# ---------------------------------------------------------------------------

def test_grad_finite_on_real_f1():
    fixed, moving = _load_fixture("f1_nov06_to_dec01")
    assert fixed.shape == (1, 1, 256, 256)
    # Full 4-level pyramid (the default our_register uses), on real longitudinal
    # data -- exactly what the oracle differentiates.
    _assert_finite_param_grad(moving, fixed)


def test_grad_finite_on_synthetic_bspline():
    torch.manual_seed(1)
    fixed = _smooth_texture()
    cg = 0.6 * torch.randn(4, 4, 2)  # mild nonrigid warp
    moving = bspline_warp(fixed, cg)
    _assert_finite_param_grad(moving, fixed, levels=_LEVELS)


# ---------------------------------------------------------------------------
# No-grad path: the wrapper is a value-preserving no-op when no image needs grad.
# ---------------------------------------------------------------------------

def test_no_grad_path_returns_detached_params():
    # When neither image requires grad, implicit_register must be a value-
    # preserving no-op: params stay detached (zero overhead for the oracle's
    # non-differentiability runs and the recovery tests).
    torch.manual_seed(1)
    fixed = _smooth_texture()
    moving = bspline_warp(fixed, 0.6 * torch.randn(4, 4, 2))
    params, _ = our_register(moving, fixed, model="bspline", levels=_LEVELS)
    assert params["control_grid"].requires_grad is False
    assert params["control_grid"].shape[-1] == 2
    assert torch.isfinite(params["control_grid"]).all()


def test_no_grad_value_matches_detached_solver():
    # The IFT wrapper must not change the converged *value* -- it only re-attaches
    # autograd history. Compare params with vs without requiring grad on moving.
    torch.manual_seed(1)
    fixed = _smooth_texture()
    moving = bspline_warp(fixed, 0.6 * torch.randn(4, 4, 2))
    p_detached, _ = our_register(moving, fixed, model="bspline", levels=_LEVELS)
    mov = moving.clone().requires_grad_(True)
    p_grad, _ = our_register(mov, fixed, model="bspline", levels=_LEVELS)
    assert torch.allclose(
        p_detached["control_grid"], p_grad["control_grid"].detach(), atol=1e-6), (
        "implicit_register changed the converged value; it must be a value-"
        "preserving passthrough (forward clones p*, all work is in backward)")
