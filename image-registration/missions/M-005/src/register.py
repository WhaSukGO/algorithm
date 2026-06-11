"""Coarse-to-fine registration entry point for M-005 (code_plan Step 1).

Exposes the pillar-standard signature

    our_register(moving, fixed, model='bspline', similarity='ssd') -> (params, warped)

and drives the forward-additive FFD Levenberg-Marquardt solver
(``src/iclk.py``, Step 2) across a 4-level Gaussian pyramid
(``shared/pyramid.py``) with a DEQ-style implicit-diff outer loop
(``src/implicit_diff.py``, Step 4).

M-005 is a **data-swap validation** of the M-002/M-004 stack against REAL
paired T1<->T1 longitudinal data (OpenNeuro ds007328 sub-001, 3 sessions
6/25/31 days apart). No synthetic warp this time: the alignment problem is
real session-to-session head pose + minor scan-day intensity variance on the
same subject + scanner. Because T1<->T1 is mono-modal, SSD is sufficient
(NCC retained as a fallback if a fixture shows bias-field-like drift).

Why bspline-path-only
---------------------
All three M-005 fixtures are ``model='bspline'`` (small non-rigid
intra-subject motion), so this port ships the **B-spline FFD driver only**.
M-002's affine IC-LK driver is intentionally dropped to keep the sandbox
lean; ``model='affine'`` / ``'rigid'`` raise ``NotImplementedError``.

Cross-level coordinate bookkeeping
----------------------------------
The FFD control grid spans the image (first/last control points on the
borders) at every pyramid level, so its lattice topology is unchanged across
the pyramid; only the per-point *displacement magnitude*, measured in
pixels-at-that-level, doubles when the resolution doubles. ``_upscale_control_grid``
does exactly that (see ``_register_bspline``).

Conventions match the rest of the pillar: images are ``(1, 1, H, W)`` float32
in ``[0, 1]``; determinism is pinned from ``BLUEBERRY_SEED`` at import (pillar
operating-manual requirement). ``align_corners`` is owned by ``shared/warp.py``
(``ALIGN_CORNERS == True``, pillar trap #3) and is never re-set here.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

from warp import bspline_warp
from pyramid import gaussian_pyramid
from iclk import lk_bspline_level
from similarity import ncc_cost
from regularizers import ffd_regularizer, LAMBDA_BEND, LAMBDA_ANCHOR
from implicit_diff import implicit_register

# Pillar rule: seed both RNGs at the entrypoint. The FFD solve is deterministic
# and RNG-free, but we honor the convention so any future stochastic component
# is reproducible.
_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
torch.manual_seed(_SEED)

DEFAULT_LEVELS = 4
DEFAULT_SIGMA = 1.0
# Per-level LM trial-step cap. The IC Hessian is assembled once per level so a
# generous cap is cheap; convergence usually trips the cost/step tolerances
# well before this.
DEFAULT_MAX_ITERS_PER_LEVEL = 50
# B-spline control-grid resolution. Defaults to 4x4 to match the M-004 FFD
# convention; a hyperparameter, not a correctness constant.
DEFAULT_FFD_GRID = (4, 4)

CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# Public similarity names -> the LM accept/reject cost the solver should use.
# 'ssd' resolves to None on purpose: that lets the solver run its built-in SSD
# default unchanged. 'ncc' is the mono-modal fallback if a fixture shows
# bias-field-like intensity drift between sessions (Avants et al., MedIA 2008).
_SIMILARITY_COSTS: dict[str, Optional[CostFn]] = {
    "ssd": None,
    "ncc": ncc_cost,
}


def our_register(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    model: str = "bspline",
    *,
    similarity: str = "ssd",
    levels: int = DEFAULT_LEVELS,
    sigma: float = DEFAULT_SIGMA,
    max_iters_per_level: int = DEFAULT_MAX_ITERS_PER_LEVEL,
    cost_fn: Optional[CostFn] = None,
    ffd_grid: tuple[int, int] = DEFAULT_FFD_GRID,
) -> tuple[dict, torch.Tensor]:
    """Register ``moving`` onto ``fixed`` and return ``(params, warped)``.

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors in [0, 1]. The recovered
        transform is the backward (sampling) map ``T`` with
        ``warped(x) = moving(T(x)) ~= fixed(x)`` (``shared/warp.py`` SEMANTICS).
    model : ``'bspline'`` (default; forward-additive FFD LM). ``'affine'`` /
        ``'rigid'`` raise ``NotImplementedError`` — M-005 ships the B-spline
        path only (all fixtures are ``model='bspline'``).
    similarity : ``'ssd'`` (default, mono-modal) or ``'ncc'`` (fallback). The
        photometric cost used for the LM accept/reject test. Maps to the right
        cost internally so callers need not import ``shared/similarity``.
    levels, sigma : Gaussian-pyramid depth and anti-alias sigma.
    max_iters_per_level : LM trial-step cap at each resolution.
    cost_fn : optional explicit scalar cost overriding ``similarity`` (escape
        hatch for sandbox tests). When given it wins; otherwise the cost is
        resolved from ``similarity``. The Gauss-Newton descent direction is the
        SSD linearization regardless (see ``iclk`` docstring).
    ffd_grid : ``(Hc, Wc)`` B-spline control-grid resolution (default 4x4).

    Returns
    -------
    (params, warped)
        ``params`` : ``{"control_grid": (Hc, Wc, 2)}`` detached
            pixel-displacement grid.
        ``warped`` : (1, 1, H, W) tensor, ``moving`` resampled under the
            recovered transform (differentiable w.r.t. the image).
    """
    _check_image(moving, "moving")
    _check_image(fixed, "fixed")
    if moving.shape != fixed.shape:
        raise ValueError(
            f"moving/fixed must match, got {tuple(moving.shape)} vs {tuple(fixed.shape)}"
        )

    # Resolve the LM accept/reject cost. An explicit cost_fn (sandbox tests)
    # wins; otherwise map the public `similarity` name. 'ssd' -> None keeps the
    # solver's built-in SSD path unchanged.
    cost_fn = _resolve_cost(similarity, cost_fn)

    # The implicit-diff backward (Step 4) takes the Gauss-Newton IFT gradient
    # from the SSD photometric *residual* (warp(moving;phi) - fixed), built
    # below via _bspline_residual. That residual is the solver's descent
    # linearization (NCC only gates LM accept/reject), so the IFT Hessian is
    # consistent with the solver geometry regardless of the `similarity` choice.

    if model == "bspline":
        hc, wc = ffd_grid
        control_grid = _register_bspline(
            moving, fixed,
            levels=levels, sigma=sigma,
            max_iters_per_level=max_iters_per_level, cost_fn=cost_fn,
            grid_shape=ffd_grid,
        )
        # Route grad through the converged transform via the implicit function
        # theorem (Step 4): the inner solve was detached, so without this the
        # params carry no gradient w.r.t. the images. No-op when neither image
        # requires grad, so recovery tests see the same detached grid value.
        flat = implicit_register(
            control_grid.reshape(-1), moving, fixed,
            _bspline_residual(hc, wc), _bspline_regularizer(hc, wc),
        )
        control_grid = flat.reshape(hc, wc, 2)
        warped = bspline_warp(moving, control_grid)
        return {"control_grid": control_grid}, warped

    if model in ("affine", "rigid"):
        raise NotImplementedError(
            f"model={model!r} is not shipped in M-005; all M-005 fixtures are "
            "model='bspline'. The affine driver lives in M-002 if needed."
        )
    raise ValueError(f"unknown model {model!r}; expected 'bspline'")


# ---------------------------------------------------------------------------
# B-spline FFD coarse-to-fine driver
# ---------------------------------------------------------------------------

def _register_bspline(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    *,
    levels: int,
    sigma: float,
    max_iters_per_level: int,
    cost_fn: Optional[CostFn],
    grid_shape: tuple[int, int],
) -> torch.Tensor:
    """Run forward-additive FFD LM on each level coarsest->finest.

    A fixed ``(Hc, Wc)`` control grid is refined at the coarsest level, then
    carried to each finer level via ``_upscale_control_grid`` (displacements
    double when the resolution doubles). lambda and the regularizer Hessian are
    reset per level inside ``lk_bspline_level``.
    """
    mov_pyr = gaussian_pyramid(moving, levels=levels, sigma=sigma)
    fix_pyr = gaussian_pyramid(fixed, levels=levels, sigma=sigma)

    control_grid: Optional[torch.Tensor] = None  # zeros (identity) at coarsest
    for lvl in reversed(range(len(mov_pyr))):  # coarsest -> finest
        control_grid, _info = lk_bspline_level(
            mov_pyr[lvl], fix_pyr[lvl],
            control_grid_init=control_grid,
            grid_shape=grid_shape,
            max_iters=max_iters_per_level,
            cost_fn=cost_fn,
        )
        if lvl > 0:
            control_grid = _upscale_control_grid(control_grid)

    return control_grid.detach().contiguous()


def _upscale_control_grid(control_grid: torch.Tensor) -> torch.Tensor:
    """Rescale FFD displacements from level k to level k-1 (2x finer).

    The control grid spans the image (first/last control points on the borders)
    at every level, so its lattice topology is unchanged across the pyramid;
    only the per-point *displacement magnitude*, measured in pixels-at-that-level,
    doubles when the resolution doubles. Pure scalar multiply (no in-place).
    """
    return control_grid * 2.0


def _bspline_residual(hc: int, wc: int) -> Callable:
    """Build the FFD photometric residual ``r(phi) = warp(moving; phi) - fixed``.

    The least-squares residual the Gauss-Newton implicit-diff Hessian is built
    from (``src/implicit_diff.py``); the FFD regularizer is supplied separately
    to the IFT Hessian via :func:`_bspline_regularizer`.
    """
    def residual(p: torch.Tensor, moving: torch.Tensor,
                 fixed: torch.Tensor) -> torch.Tensor:
        return (bspline_warp(moving, p.reshape(hc, wc, 2)) - fixed).reshape(-1)
    return residual


def _bspline_regularizer(hc: int, wc: int) -> Callable:
    """Build the FFD regularizer ``R(phi)`` (bending energy + corner anchor).

    A pure function of the control grid (no grid_sample), so the implicit-diff
    backward can take its exact Hessian via autograd safely. That constant
    quadratic Hessian is added to the Gauss-Newton photometric Hessian, exactly
    as ``lk_bspline_level`` folds ``reg_H`` into its normal equations — the
    regularizer is part of what makes ``phi*`` stationary, so the IFT Hessian
    must include it. ``R`` does not depend on the images, so it contributes
    nothing to the input VJP.
    """
    def regularizer(p: torch.Tensor) -> torch.Tensor:
        return ffd_regularizer(p.reshape(hc, wc, 2), LAMBDA_BEND, LAMBDA_ANCHOR)
    return regularizer


def _resolve_cost(similarity: str, cost_fn: Optional[CostFn]) -> Optional[CostFn]:
    """Pick the LM accept/reject cost from the public ``similarity`` name.

    An explicit ``cost_fn`` (sandbox tests / advanced callers) always wins.
    Otherwise ``similarity`` is looked up in :data:`_SIMILARITY_COSTS`: ``'ssd'``
    -> ``None`` (solver uses its built-in SSD, path unchanged), ``'ncc'`` ->
    :func:`similarity.ncc_cost`. An unknown name raises rather than silently
    falling back to SSD.
    """
    if cost_fn is not None:
        return cost_fn
    if similarity not in _SIMILARITY_COSTS:
        raise ValueError(
            f"unknown similarity {similarity!r}; expected one of "
            f"{sorted(_SIMILARITY_COSTS)}"
        )
    return _SIMILARITY_COSTS[similarity]


def _check_image(t: torch.Tensor, name: str) -> None:
    if t.dim() != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"{name} must be (1,1,H,W), got {tuple(t.shape)}")
