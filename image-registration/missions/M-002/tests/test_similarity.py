"""Sandbox unit tests for src/similarity.py (M-002 code_plan Step 3).

Run inside the pillar container (`make shell` then `pytest`). Correctness +
float64 ``torch.autograd.gradcheck`` only; mission pass/fail is decided by the
oracle, not by these tests.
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

from src.similarity import ncc, ncc_cost, ssd  # noqa: E402


def _toy(h: int = 16, w: int = 16, seed: int = 0) -> torch.Tensor:
    """A smooth, non-degenerate 16x16 toy patch in float64 for gradcheck."""
    g = torch.Generator().manual_seed(seed)
    ys = torch.linspace(-1, 1, h, dtype=torch.float64)
    xs = torch.linspace(-1, 1, w, dtype=torch.float64)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base = 0.5 + 0.25 * torch.sin(3.0 * xx + 0.7) * torch.cos(2.0 * yy - 0.4)
    noise = 0.01 * torch.randn(h, w, generator=g, dtype=torch.float64)
    return base + noise


# ---------------------------------------------------------------------------
# Value sanity
# ---------------------------------------------------------------------------

def test_ssd_zero_on_identical():
    a = _toy()
    assert float(ssd(a, a)) == 0.0


def test_ssd_positive_and_matches_naive():
    a = _toy(seed=1)
    b = _toy(seed=2)
    val = ssd(a, b)
    assert float(val) > 0.0
    # Compensated reduction must agree with the naive sum to float64 precision.
    naive = ((a - b) ** 2).sum()
    assert torch.allclose(val, naive, rtol=0, atol=1e-9)


def test_ncc_unit_on_identical():
    a = _toy()
    assert torch.allclose(ncc(a, a), torch.tensor(1.0, dtype=torch.float64), atol=1e-9)


def test_ncc_symmetric():
    a = _toy(seed=1)
    b = _toy(seed=2)
    assert torch.allclose(ncc(a, b), ncc(b, a), atol=1e-12)


def test_ncc_invariant_to_affine_intensity():
    # The whole point of NCC for brain_mri_real: a global intensity gain+bias
    # must leave the correlation unchanged (SSD would not).
    a = _toy(seed=3)
    b = 2.5 * a + 0.3
    assert torch.allclose(ncc(a, b), torch.tensor(1.0, dtype=torch.float64), atol=1e-9)
    # ...and ncc_cost collapses to ~0 there.
    assert float(ncc_cost(a, b)) < 1e-8


def test_ncc_detects_anti_correlation():
    # Signed Pearson form (not Avants' squared form) must score an inverted
    # image as -1, i.e. a worst-case match, not a perfect one.
    a = _toy(seed=4)
    assert torch.allclose(ncc(a, -a), torch.tensor(-1.0, dtype=torch.float64), atol=1e-9)


def test_ncc_in_range():
    a = _toy(seed=5)
    b = _toy(seed=6)
    val = float(ncc(a, b))
    assert -1.0 - 1e-9 <= val <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Differentiability: float64 gradcheck (Step 3 acceptance)
# ---------------------------------------------------------------------------

def test_ssd_gradcheck_float64():
    a = _toy(seed=7).requires_grad_(True)
    b = _toy(seed=8)
    assert torch.autograd.gradcheck(lambda x: ssd(x, b), (a,), eps=1e-6, atol=1e-6)


def test_ncc_gradcheck_float64():
    a = _toy(seed=9).requires_grad_(True)
    b = _toy(seed=10)
    assert torch.autograd.gradcheck(lambda x: ncc(x, b), (a,), eps=1e-6, atol=1e-6)


def test_ncc_cost_gradcheck_float64():
    a = _toy(seed=11).requires_grad_(True)
    b = _toy(seed=12)
    assert torch.autograd.gradcheck(lambda x: ncc_cost(x, b), (a,), eps=1e-6, atol=1e-6)


def test_grads_finite_and_nonzero():
    a = _toy(seed=13).requires_grad_(True)
    b = _toy(seed=14)
    for fn in (ssd, ncc, ncc_cost):
        (grad,) = torch.autograd.grad(fn(a, b), a, retain_graph=False)
        assert grad.shape == a.shape
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
