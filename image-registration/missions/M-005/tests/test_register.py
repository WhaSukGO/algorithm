"""Sandbox recovery test for src/register.py (M-005 code_plan Step 1).

Run inside the pillar container (`docker compose run ... pytest`), where torch
2.4 CPU lives. This verifies that the coarse-to-fine FFD driver actually
reduces the misalignment on a REAL longitudinal T1<->T1 pair (fixture f1,
sub-001 ses nov06 -> ses dec01, 25 days apart). Mission pass/fail is still
decided ONLY by the oracle (tests/eval_vs_simpleitk.py); this is a correctness
smoke test, not the oracle gate.

Unlike M-002's synthetic recovery tests, the transform here is unknown (real
acquisition motion), so the assertion is convention-free: registration must
drive the fixed-vs-warped RMSE below the un-registered RMSE.

The import path mirrors the oracle: both the mission ``src/`` and the pillar
``shared/`` are prepended to sys.path, then ``register`` is imported as a
top-level module (pillar trap #1 — absolute imports, no parent package).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

# Replicate the oracle's import setup: src/ wins, shared/ is the fallback.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = os.path.dirname(_HERE)                       # missions/M-005
_SRC = os.path.join(_SANDBOX, "src")
_PILLAR = os.path.dirname(os.path.dirname(_SANDBOX))    # image-registration
_SHARED = os.path.join(_PILLAR, "shared")
_DATA = os.path.join(_PILLAR, "data", "m005")
for _p in (_SRC, _SHARED):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from register import our_register  # noqa: E402


def _load_fixture(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a (fixed, moving) pair as (1,1,256,256) float32 tensors in [0,1]."""
    fixed = np.load(os.path.join(_DATA, name, "fixed.npy"))
    moving = np.load(os.path.join(_DATA, name, "moving.npy"))
    fixed_t = torch.from_numpy(fixed).to(torch.float32).unsqueeze(0).unsqueeze(0)
    moving_t = torch.from_numpy(moving).to(torch.float32).unsqueeze(0).unsqueeze(0)
    return fixed_t, moving_t


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def _interior(t: torch.Tensor, m: int = 16) -> torch.Tensor:
    """Crop a border so resample padding near edges does not pollute the RMSE."""
    return t[..., m:-m, m:-m]


def test_register_f1_reduces_rmse():
    fixed, moving = _load_fixture("f1_nov06_to_dec01")
    assert fixed.shape == (1, 1, 256, 256)
    assert moving.shape == (1, 1, 256, 256)

    before = _rmse(_interior(moving), _interior(fixed))
    params, warped = our_register(moving, fixed, model="bspline", similarity="ssd")
    after = _rmse(_interior(warped), _interior(fixed))

    # Shape / finiteness contract.
    assert params["control_grid"].shape[-1] == 2
    assert torch.isfinite(params["control_grid"]).all()
    assert torch.isfinite(warped).all()

    # Sanity (NOT the oracle gate): registration must improve alignment.
    assert after < before, (
        f"registration did not reduce RMSE: before={before:.4e} after={after:.4e}"
    )


def test_affine_model_not_shipped():
    fixed, moving = _load_fixture("f1_nov06_to_dec01")
    try:
        our_register(moving, fixed, model="affine")
    except NotImplementedError:
        return
    raise AssertionError("model='affine' should raise NotImplementedError in M-005")
