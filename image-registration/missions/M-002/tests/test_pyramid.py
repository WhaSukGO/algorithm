"""Sandbox unit tests for src/pyramid.py (M-002 code_plan Step 2).

Run inside the pillar container (`make shell` then `pytest`). Correctness +
autograd smoke only; mission pass/fail is decided by the oracle.
"""

from __future__ import annotations

import os
import sys

import torch

# Make `src` importable whether pytest is run from the sandbox dir or repo root.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = os.path.dirname(_HERE)
if _SANDBOX not in sys.path:
    sys.path.insert(0, _SANDBOX)

from src.pyramid import gaussian_pyramid  # noqa: E402


def _toy_image(h: int = 64, w: int = 80) -> torch.Tensor:
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    img = 0.5 + 0.25 * torch.sin(3.0 * xx + 0.7) * torch.cos(2.0 * yy - 0.4)
    return img.to(torch.float32).unsqueeze(0).unsqueeze(0)


def test_level_count_and_shapes_halve():
    img = _toy_image(64, 80)
    pyr = gaussian_pyramid(img, levels=4)
    assert len(pyr) == 4
    assert pyr[0].shape == (1, 1, 64, 80)
    # Each level halves (floor) in both dims.
    assert pyr[1].shape == (1, 1, 32, 40)
    assert pyr[2].shape == (1, 1, 16, 20)
    assert pyr[3].shape == (1, 1, 8, 10)


def test_finest_level_is_input():
    img = _toy_image()
    pyr = gaussian_pyramid(img, levels=3)
    assert torch.equal(pyr[0], img)


def test_intensity_range_preserved():
    # A normalized-Gaussian blur is a convex combination, so it cannot push
    # values outside the input's [min, max]; decimation only subsamples.
    img = _toy_image()
    for lvl in gaussian_pyramid(img, levels=4):
        assert float(lvl.min()) >= float(img.min()) - 1e-5
        assert float(lvl.max()) <= float(img.max()) + 1e-5
        assert torch.isfinite(lvl).all()


def test_all_levels_finite_and_no_nan():
    img = _toy_image()
    for lvl in gaussian_pyramid(img, levels=4):
        assert torch.isfinite(lvl).all()


def test_autograd_through_pyramid_is_finite():
    img = _toy_image().requires_grad_(True)
    pyr = gaussian_pyramid(img, levels=4)
    # Loss touches every level so gradients flow through all blur/decimate ops.
    loss = sum(lvl.pow(2).mean() for lvl in pyr)
    (grad,) = torch.autograd.grad(loss, img)
    assert grad.shape == img.shape
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_levels_one_returns_only_input():
    img = _toy_image()
    pyr = gaussian_pyramid(img, levels=1)
    assert len(pyr) == 1
    assert torch.equal(pyr[0], img)
