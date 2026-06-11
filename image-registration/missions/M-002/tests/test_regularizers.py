"""Unit tests for src/regularizers.py (M-002 Step 6, FFD regularizer).

Run in the container (torch + pytest); the host has no torch. These tests pin
the *domain-correctness* properties a registration expert would check, not just
that the code runs:

  * bending energy is zero on the affine null space (the property that makes
    the corner-anchor gauge fix necessary),
  * the corner anchor sees only the 4 corners,
  * both terms are differentiable (float64 gradcheck).
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import regularizers as reg  # noqa: E402


def _affine_grid(hc, wc, alpha, beta, gamma, dtype=torch.float64):
    """Control grid whose displacement is affine in lattice coords (i, j):
    disp[ch] = alpha[ch] + beta[ch]*i + gamma[ch]*j. Bending energy must
    vanish on this family (it is the null space of the curvature penalty)."""
    ii = torch.arange(hc, dtype=dtype).view(hc, 1).expand(hc, wc)
    jj = torch.arange(wc, dtype=dtype).view(1, wc).expand(hc, wc)
    chans = []
    for ch in range(2):
        chans.append(alpha[ch] + beta[ch] * ii + gamma[ch] * jj)
    return torch.stack(chans, dim=-1)  # (hc, wc, 2)


def test_bending_energy_zero_on_zero_grid():
    cg = torch.zeros(4, 4, 2, dtype=torch.float64)
    assert reg.bending_energy(cg).item() == 0.0


def test_bending_energy_zero_on_affine_field():
    # Pure affine (constant + linear) displacement -> zero curvature.
    cg = _affine_grid(5, 5, alpha=[0.7, -1.3], beta=[0.2, 0.05], gamma=[-0.1, 0.3])
    assert reg.bending_energy(cg).item() < 1e-10


def test_bending_energy_positive_on_curved_field():
    cg = torch.zeros(4, 4, 2, dtype=torch.float64)
    # A single bumped interior control point injects curvature in dx.
    cg[1, 1, 0] = 1.0
    assert reg.bending_energy(cg).item() > 0.0


def test_corner_anchor_zero_on_zero_corners():
    cg = torch.zeros(4, 4, 2, dtype=torch.float64)
    # Interior displacement must NOT register in the corner anchor.
    cg[1, 2, 0] = 5.0
    cg[2, 1, 1] = -3.0
    assert reg.corner_anchor(cg).item() == 0.0


def test_corner_anchor_counts_only_corners():
    cg = torch.zeros(3, 3, 2, dtype=torch.float64)
    cg[0, 0, 0] = 2.0       # dx at a corner -> 4
    cg[2, 2, 1] = 3.0       # dy at opposite corner -> 9
    assert abs(reg.corner_anchor(cg).item() - 13.0) < 1e-12


def test_ffd_regularizer_is_weighted_sum():
    cg = torch.randn(4, 4, 2, dtype=torch.float64)
    lb, la = 0.02, 0.5
    expected = lb * reg.bending_energy(cg) + la * reg.corner_anchor(cg)
    got = reg.ffd_regularizer(cg, lambda_bend=lb, lambda_anchor=la)
    assert torch.allclose(got, expected)


def test_bending_energy_gradcheck():
    cg = torch.randn(4, 4, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(reg.bending_energy, (cg,), eps=1e-6, atol=1e-6)


def test_ffd_regularizer_gradcheck():
    cg = torch.randn(4, 4, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda g: reg.ffd_regularizer(g), (cg,), eps=1e-6, atol=1e-6)


def test_bending_energy_no_inplace_grad_error():
    # Sanity: a full backward through bending_energy is finite (no in-place op
    # broke the graph). This is the property the pillar manual cares about.
    cg = torch.randn(4, 4, 2, dtype=torch.float64, requires_grad=True)
    g, = torch.autograd.grad(reg.bending_energy(cg), cg)
    assert torch.isfinite(g).all()
