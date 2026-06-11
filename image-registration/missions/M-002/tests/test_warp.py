"""Sandbox unit tests for src/warp.py (M-002 code_plan Step 1).

Run inside the pillar container (`make shell` then `pytest`), since torch
2.4 CPU lives there. These are correctness + autograd smoke tests; mission
pass/fail is decided only by the oracle (tests/eval_vs_simpleitk.py).
"""

from __future__ import annotations

import os
import sys
import math

import torch

# Make `src` importable whether pytest is run from the sandbox dir or repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = os.path.dirname(_HERE)
if _SANDBOX not in sys.path:
    sys.path.insert(0, _SANDBOX)

from src.warp import affine_warp, bspline_warp, ALIGN_CORNERS  # noqa: E402


def _toy_image(h: int = 48, w: int = 48) -> torch.Tensor:
    """Smooth, non-symmetric image so warps are observable and grads are nonzero."""
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = 0.5 + 0.25 * torch.sin(3.0 * xx + 0.7) * torch.cos(2.0 * yy - 0.4)
    return img.to(torch.float32).unsqueeze(0).unsqueeze(0)


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def test_align_corners_pinned_true():
    # Guards the deliberate deviation from the code_plan; see warp.py header.
    assert ALIGN_CORNERS is True


def test_affine_identity_is_noop():
    img = _toy_image()
    eye = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out = affine_warp(img, eye)
    assert out.shape == img.shape
    assert _rmse(out, img) < 1e-6


def test_affine_translation_roundtrip():
    img = _toy_image()
    fwd = torch.tensor([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0]])
    inv = torch.tensor([[1.0, 0.0, -4.0], [0.0, 1.0, 3.0]])
    back = affine_warp(affine_warp(img, fwd), inv)
    # Compare interior to avoid border-padding contamination.
    c = img[..., 8:-8, 8:-8]
    cb = back[..., 8:-8, 8:-8]
    assert _rmse(cb, c) < 2e-3


def test_affine_rotation_is_not_noop_but_finite():
    img = _toy_image()
    rad = math.radians(10.0)
    rot = torch.tensor(
        [[math.cos(rad), -math.sin(rad), 0.0],
         [math.sin(rad), math.cos(rad), 0.0]]
    )
    out = affine_warp(img, rot)
    assert torch.isfinite(out).all()
    assert _rmse(out, img) > 1e-4  # rotation actually moved pixels


def test_affine_autograd_grad_finite_and_nonzero():
    img = _toy_image()
    fixed = affine_warp(img, torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]]))
    matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
    warped = affine_warp(img, matrix)
    loss = torch.mean((warped - fixed) ** 2)
    (grad,) = torch.autograd.grad(loss, matrix)
    assert grad.shape == (2, 3)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0  # translation columns must carry signal


def test_bspline_zero_grid_is_noop():
    img = _toy_image()
    cg = torch.zeros(4, 4, 2)
    out = bspline_warp(img, cg)
    assert out.shape == img.shape
    assert _rmse(out, img) < 1e-6


def test_bspline_nonzero_grid_moves_and_is_finite():
    img = _toy_image()
    cg = torch.zeros(4, 4, 2)
    cg[1, 1, 0] = 3.0  # 3 px x-displacement at one control point
    out = bspline_warp(img, cg)
    assert torch.isfinite(out).all()
    assert _rmse(out, img) > 1e-4


def test_bspline_autograd_grad_finite():
    img = _toy_image()
    fixed = bspline_warp(img, 0.5 * torch.ones(4, 4, 2))
    cg = torch.zeros(4, 4, 2, requires_grad=True)
    warped = bspline_warp(img, cg)
    loss = torch.mean((warped - fixed) ** 2)
    (grad,) = torch.autograd.grad(loss, cg)
    assert grad.shape == (4, 4, 2)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
