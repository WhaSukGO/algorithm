"""Sandbox tests for the DEQ-style implicit-diff wrapper (M-002 code_plan Step 9).

Run inside the pillar container (`make shell` then `pytest`), where torch 2.4
CPU lives. Mission pass/fail is decided ONLY by the oracle
(tests/eval_vs_simpleitk.py); these are correctness checks on the outer
gradient the implicit-function theorem produces.

The headline check (`test_param_grad_matches_central_difference`) validates the
implicit gradient the way the Step 9 plan specifies: the autograd gradient of a
scalar of the converged params w.r.t. the moving image must equal a central
finite-difference of *re-running the whole solver*. We compare a directional
derivative (one random unit perturbation of the image) so the finite-difference
costs two extra solves rather than one-per-pixel.

The remaining tests guard against `torch.autograd.grad` regressions on the other
fixture families (rotate / affine / B-spline): the gradient must be finite and
non-trivial, which is the `differentiable_ok` property the oracle requires on
all 5 fixtures.
"""

from __future__ import annotations

import math
import os
import sys

import torch

# Make `src` importable whether pytest runs from the sandbox dir or repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = os.path.dirname(_HERE)
if _SANDBOX not in sys.path:
    sys.path.insert(0, _SANDBOX)

from src.register import our_register  # noqa: E402
from src.warp import affine_warp  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_texture(h: int = 32, w: int = 32) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# The implicit gradient vs a central finite-difference of the solver.
# ---------------------------------------------------------------------------

def test_param_grad_matches_central_difference():
    torch.manual_seed(0)
    fixed = _smooth_texture()
    # synth_translate-style pair: a small known sub-integer backward shift.
    moving = affine_warp(fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))

    # Random scalar of the converged params, L = <c, vec(p*)>, so dL/dtheta is a
    # directional probe of the full Jacobian dp*/dtheta.
    c = torch.randn(6, dtype=torch.float32)

    def loss_of(mov: torch.Tensor) -> torch.Tensor:
        params, _ = our_register(mov, fixed, model="affine")
        return (params["matrix"].reshape(-1) * c).sum()

    # --- autograd (implicit-function-theorem) gradient w.r.t. the image -------
    mov = moving.clone().requires_grad_(True)
    L = loss_of(mov)
    assert L.requires_grad, "params must carry grad once moving requires grad"
    (grad_auto,) = torch.autograd.grad(L, mov)
    assert grad_auto.shape == mov.shape
    assert torch.isfinite(grad_auto).all()
    assert grad_auto.abs().sum() > 0

    # --- central finite-difference of the solver along a random direction -----
    direction = torch.randn_like(moving)
    direction = direction / direction.norm()
    eps = 1e-3
    with torch.no_grad():
        l_plus = float(loss_of(moving + eps * direction))
        l_minus = float(loss_of(moving - eps * direction))
    fd_dir = (l_plus - l_minus) / (2.0 * eps)
    ad_dir = float((grad_auto * direction).sum())

    # Both numbers carry solver-convergence noise; a relative+absolute band
    # keeps the check meaningful without being flaky.
    assert math.isclose(ad_dir, fd_dir, rel_tol=5e-2, abs_tol=5e-3), (
        f"implicit grad directional derivative {ad_dir:.6e} disagrees with "
        f"central finite difference {fd_dir:.6e}"
    )


# ---------------------------------------------------------------------------
# Differentiability (finite, non-trivial grad) on the other fixture families.
# ---------------------------------------------------------------------------

def _assert_finite_param_grad(moving: torch.Tensor, fixed: torch.Tensor,
                              model: str = "affine", **kw) -> None:
    mov = moving.clone().requires_grad_(True)
    params, _ = our_register(mov, fixed, model=model, **kw)
    key = "matrix" if model == "affine" else "control_grid"
    scalar = (params[key].reshape(-1) ** 2).sum()
    assert scalar.requires_grad
    (grad,) = torch.autograd.grad(scalar, mov)
    assert grad.shape == mov.shape
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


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
    # Small random FFD control grid -> mild nonrigid warp.
    cg = 0.6 * torch.randn(4, 4, 2)
    from src.warp import bspline_warp  # local import: only this test needs it
    moving = bspline_warp(fixed, cg)
    _assert_finite_param_grad(moving, fixed, model="bspline")


def test_grad_finite_under_ncc_accept_reject():
    """Gauss-Newton IFT (Step 12) must still produce a finite, non-trivial image
    gradient when the solver selects NCC for the LM accept/reject test (the
    brain_mri_real path). The IFT Hessian is assembled from the SSD *residual*
    (the solver's descent linearization, not the accept/reject metric), so
    differentiability holds independently of the `similarity` selection — this
    guards the Step 12 deviation from breaking the brain-MRI differentiable_ok
    gate."""
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 1.5, 0, 1, -1.0))
    _assert_finite_param_grad(moving, fixed, model="affine", similarity="ncc")


def test_no_grad_path_returns_detached_params():
    # When neither image requires grad, the wrapper must be a value-preserving
    # no-op: params stay effectively detached (zero overhead for the oracle's
    # non-differentiability runs and the Step 5/7 recovery tests).
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 2.0, 0, 1, -1.5))
    params, _ = our_register(moving, fixed, model="affine")
    assert params["matrix"].requires_grad is False
    assert params["matrix"].shape == (2, 3)
    assert torch.isfinite(params["matrix"]).all()
