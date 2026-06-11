"""Sandbox recovery tests for src/register.py (M-002 code_plan Step 5).

Run inside the pillar container (`make shell` then `pytest`), where torch 2.4
CPU lives. These verify that the coarse-to-fine IC-LK driver actually recovers
the synthetic transforms behind the synth_translate / synth_rotate15 /
synth_affine fixtures. Mission pass/fail is still decided ONLY by the oracle
(tests/eval_vs_simpleitk.py); these are correctness smoke tests.

We build the fixtures inline (rather than loading data/) so the test is
independent of `make data` and runs the moment torch is importable. The toy
images mirror the generator's families (band-limited-noise-like smooth texture,
softened checkerboard) closely enough to exercise the same convergence
behavior at a smaller, faster 96x96 size.

Recovery is asserted convention-free: registration must drive the
fixed-vs-warped RMSE far below the un-registered RMSE. This avoids re-deriving
the backward/forward inverse-map sign convention in the test and instead checks
the property that actually matters -- the warp lines the images up.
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

from src.register import our_register, _upscale_affine  # noqa: E402
from src.warp import affine_warp  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_texture(h: int = 96, w: int = 96) -> torch.Tensor:
    """Smooth, non-symmetric, broadband texture (gradients nonzero everywhere)."""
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


def _soft_checker(h: int = 96, w: int = 96, tile: int = 12) -> torch.Tensor:
    """Softened checkerboard -- the rotate15 fixture family."""
    ys = (torch.arange(h) // tile) % 2
    xs = (torch.arange(w) // tile) % 2
    board = (ys.unsqueeze(1) ^ xs.unsqueeze(0)).to(torch.float32)
    img = board.unsqueeze(0).unsqueeze(0)
    # Blur the discontinuities so the photometric gradient is well-defined.
    coords = torch.arange(-2, 3, dtype=torch.float32)
    kernel = torch.exp(-(coords ** 2) / 2.0)
    kernel = kernel / kernel.sum()
    import torch.nn.functional as F
    img = F.conv2d(F.pad(img, (2, 2, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    img = F.conv2d(F.pad(img, (0, 0, 2, 2), mode="reflect"), kernel.view(1, 1, -1, 1))
    return img.to(torch.float32)


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def _interior(t: torch.Tensor, m: int = 12) -> torch.Tensor:
    """Crop a border so resample padding near edges does not pollute the RMSE."""
    return t[..., m:-m, m:-m]


def _affine_2x3(m00, m01, m02, m10, m11, m12) -> torch.Tensor:
    return torch.tensor([[m00, m01, m02], [m10, m11, m12]], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Recovery tests: registering `moving` onto `fixed` must collapse the RMSE.
# ---------------------------------------------------------------------------

def _assert_recovers(fixed: torch.Tensor, moving: torch.Tensor,
                     *, max_after: float, max_ratio: float) -> None:
    before = _rmse(_interior(moving), _interior(fixed))
    params, warped = our_register(moving, fixed, model="affine")
    after = _rmse(_interior(warped), _interior(fixed))
    assert params["matrix"].shape == (2, 3)
    assert torch.isfinite(params["matrix"]).all()
    assert torch.isfinite(warped).all()
    assert after < max_after, f"registered RMSE {after:.2e} not below {max_after:.0e}"
    assert after < max_ratio * before, (
        f"registration did not improve enough: before={before:.2e} "
        f"after={after:.2e} (need after < {max_ratio} * before)"
    )


def test_recovers_translation():
    fixed = _smooth_texture()
    # moving is `fixed` shifted; backward map of a few pixels.
    moving = affine_warp(fixed, _affine_2x3(1, 0, 4.0, 0, 1, -3.0))
    _assert_recovers(fixed, moving, max_after=5e-3, max_ratio=0.2)


def test_recovers_rotation15():
    fixed = _soft_checker()
    rad = math.radians(15.0)
    rot = _affine_2x3(math.cos(rad), -math.sin(rad), 0.0,
                      math.sin(rad), math.cos(rad), 0.0)
    moving = affine_warp(fixed, rot)
    # Checkerboard self-similarity makes this the hardest synthetic case;
    # the pyramid should still cut the misalignment by >2x.
    _assert_recovers(fixed, moving, max_after=4e-2, max_ratio=0.5)


def test_recovers_affine():
    fixed = _smooth_texture()
    # Near-identity 6-DoF affine: small shear/scale + translation.
    moving = affine_warp(fixed, _affine_2x3(1.03, 0.02, 2.5,
                                            -0.015, 0.98, -1.5))
    _assert_recovers(fixed, moving, max_after=5e-3, max_ratio=0.3)


def test_identity_pair_is_stable():
    # Already aligned: registration must not wander far from identity.
    fixed = _smooth_texture()
    params, warped = our_register(fixed.clone(), fixed, model="affine")
    eye = _affine_2x3(1, 0, 0, 0, 1, 0)
    assert torch.allclose(params["matrix"], eye, atol=2e-2)
    assert _rmse(_interior(warped), _interior(fixed)) < 1e-3


# ---------------------------------------------------------------------------
# Differentiability through the returned warp (full implicit-diff is Step 9).
# ---------------------------------------------------------------------------

def test_warp_path_is_differentiable_wrt_image():
    fixed = _smooth_texture()
    moving = affine_warp(fixed, _affine_2x3(1, 0, 3.0, 0, 1, 2.0))
    params, _ = our_register(moving, fixed, model="affine")
    # The recovered matrix is detached; the warp of a grad-requiring image
    # must still produce a finite gradient (image-space autograd path).
    mov = moving.clone().requires_grad_(True)
    warped = affine_warp(mov, params["matrix"])
    loss = torch.mean((warped - fixed) ** 2)
    (grad,) = torch.autograd.grad(loss, mov)
    assert grad.shape == mov.shape
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Cross-level bookkeeping unit check.
# ---------------------------------------------------------------------------

def test_upscale_affine_doubles_only_translation():
    m = _affine_2x3(1.1, 0.2, 3.0, -0.1, 0.9, -4.0)
    up = _upscale_affine(m)
    # Linear block unchanged.
    assert torch.allclose(up[:, :2], m[:, :2])
    # Translation doubled.
    assert torch.allclose(up[:, 2], m[:, 2] * 2.0)


def test_bspline_model_not_yet_implemented():
    fixed = _smooth_texture()
    try:
        our_register(fixed, fixed, model="bspline")
    except NotImplementedError:
        return
    raise AssertionError("model='bspline' should raise NotImplementedError until Step 7")
