"""Differentiable spatial warps for M-002 (IC-LK image registration).

Two public functions, both fully autograd-differentiable w.r.t. their
transform parameters *and* the image, with no in-place ops on tensors that
require grad:

    affine_warp(moving, matrix)         # matrix: (2,3), see SEMANTICS below
    bspline_warp(moving, control_grid)  # control_grid: (Hc,Wc,2) px displacement

Image tensors are (1, 1, H, W) float32 in [0, 1] (pillar convention).

------------------------------------------------------------------------
SEMANTICS (read carefully — sign/inverse mistakes here are the #1 source
of "off by a transform" registration bugs):

We use the *backward (sampling) map* convention, which is what
``grid_sample`` naturally consumes and what the IC-LK solver wants in its
hot loop (no matrix inverse on the forward path):

    warped(x_fixed) = moving( T(x_fixed) )

i.e. the transform maps a coordinate in the FIXED frame to the location in
the MOVING image that should be sampled there. Registration therefore
recovers the transform that *pulls* `moving` back onto `fixed`; this is the
inverse of the "forward" transform that the fixture generator applied to
`fixed` to synthesize `moving`. (`tests/generate_fixtures.py` records the
forward ground-truth matrix; the oracle reconciles the inverse when it
reports `params_l2`. Pass/fail is intensity RMSE, which is convention-free.)

Coordinates are center-origin pixel coordinates for the affine matrix:

        [u]   [m00 m01 m02] [x]
        [v] = [m10 m11 m12] [y]
                            [1]

with (x, y, u, v) measured in pixels from the image center.

------------------------------------------------------------------------
ALIGN_CORNERS:

We pin ``align_corners=True`` (see ALIGN_CORNERS below) to match
``algorithm/image-registration/tests/generate_fixtures.py``, which generated
*every* fixture's `moving` image with ``align_corners=True``. The M-002
code_plan Step 1 text suggested ``False``; we deviate deliberately. Using
``False`` rescales normalized coordinates by a factor of (N-1)/N and offsets
them by half a pixel at the borders — an affine can absorb that, but the
limited-DoF (4x4) B-spline control grids on the FFD fixtures cannot, which
would put an artificial floor under our RMSE. The deviation is logged in
this mission's CHANGELOG.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Single source of truth for the resampling convention. Matches the fixture
# generator. Do NOT flip this without re-reading the ALIGN_CORNERS note above.
ALIGN_CORNERS = True


# ---------------------------------------------------------------------------
# Affine
# ---------------------------------------------------------------------------

def affine_warp(moving: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Resample ``moving`` under the 2x3 backward affine ``matrix``.

    Parameters
    ----------
    moving : (1, 1, H, W) tensor
    matrix : (2, 3) tensor, center-origin pixel-space backward map (see
        module SEMANTICS). May require grad.

    Returns
    -------
    (1, 1, H, W) tensor — ``moving`` sampled at ``matrix @ [x, y, 1]``.
    """
    if moving.dim() != 4 or moving.shape[:2] != (1, 1):
        raise ValueError(f"moving must be (1,1,H,W), got {tuple(moving.shape)}")
    if matrix.shape != (2, 3):
        raise ValueError(f"matrix must be (2,3), got {tuple(matrix.shape)}")

    _, _, h, w = moving.shape
    dtype, device = moving.dtype, moving.device

    # Center-origin pixel grid for the *output* (fixed) frame.
    ys = torch.arange(h, dtype=dtype, device=device) - (h - 1) / 2.0
    xs = torch.arange(w, dtype=dtype, device=device) - (w - 1) / 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    coords = torch.stack([gx, gy, ones], dim=-1)  # (H, W, 3)

    # Apply the backward map: (H,W,2) sampling coords in moving's pixel frame.
    src = torch.einsum("hwc,kc->hwk", coords, matrix.to(dtype))  # (H, W, 2)

    grid = _pixels_to_norm_grid(src[..., 0], src[..., 1], h, w)
    return F.grid_sample(
        moving, grid, mode="bilinear",
        padding_mode="border", align_corners=ALIGN_CORNERS,
    )


# ---------------------------------------------------------------------------
# B-spline free-form deformation (FFD)
# ---------------------------------------------------------------------------

def bspline_warp(moving: torch.Tensor, control_grid: torch.Tensor) -> torch.Tensor:
    """Resample ``moving`` under a cubic B-spline FFD.

    Parameters
    ----------
    moving : (1, 1, H, W) tensor
    control_grid : (Hc, Wc, 2) tensor — control-point displacements in
        PIXELS, (dx, dy) order. May require grad.

    Returns
    -------
    (1, 1, H, W) tensor — ``moving`` sampled at identity + dense displacement.
    """
    if moving.dim() != 4 or moving.shape[:2] != (1, 1):
        raise ValueError(f"moving must be (1,1,H,W), got {tuple(moving.shape)}")
    if control_grid.dim() != 3 or control_grid.shape[-1] != 2:
        raise ValueError(
            f"control_grid must be (Hc,Wc,2), got {tuple(control_grid.shape)}")

    _, _, h, w = moving.shape
    dtype, device = moving.dtype, moving.device
    hc, wc, _ = control_grid.shape

    # Separable cubic B-spline densification: disp[..,c] = By @ ctrl[:,:,c] @ Bx^T
    by = _cubic_bspline_basis(h, hc, dtype, device)   # (H, Hc)
    bx = _cubic_bspline_basis(w, wc, dtype, device)   # (W, Wc)
    cg = control_grid.to(dtype)
    disp_x = by @ cg[..., 0] @ bx.t()  # (H, W) px displacement in x
    disp_y = by @ cg[..., 1] @ bx.t()  # (H, W) px displacement in y

    # Identity sampling grid (fixed frame) + displacement, both in pixels.
    ys = torch.arange(h, dtype=dtype, device=device) - (h - 1) / 2.0
    xs = torch.arange(w, dtype=dtype, device=device) - (w - 1) / 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    src_x = gx + disp_x
    src_y = gy + disp_y

    grid = _pixels_to_norm_grid(src_x, src_y, h, w)
    return F.grid_sample(
        moving, grid, mode="bilinear",
        padding_mode="border", align_corners=ALIGN_CORNERS,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pixels_to_norm_grid(px_x: torch.Tensor, px_y: torch.Tensor,
                         h: int, w: int) -> torch.Tensor:
    """Center-origin pixel coords -> grid_sample [-1,1] grid, shape (1,H,W,2).

    With ``align_corners=True`` the mapping from a pixel index in [0, N-1] to
    [-1, 1] is linear with slope 2/(N-1); a center-origin coordinate ``p``
    (= index - (N-1)/2) therefore maps to ``2 p / (N-1)``.
    """
    norm_x = 2.0 * px_x / (w - 1)
    norm_y = 2.0 * px_y / (h - 1)
    return torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)


def _cubic_bspline_basis(n_out: int, n_ctrl: int,
                         dtype: torch.dtype, device) -> torch.Tensor:
    """Uniform cubic B-spline basis matrix of shape (n_out, n_ctrl).

    Row ``i`` holds the weights of each control point at output sample ``i``,
    using the standard approximating cubic B-spline kernel (Rueckert TMI 1999,
    §III). Control points are placed uniformly over [0, n_out-1] so the first
    and last control points sit on the image borders. Returned as a constant
    tensor (no grad needed); the differentiable dependence on the control
    grid comes from the subsequent matmul.
    """
    if n_ctrl < 2:
        raise ValueError("need at least 2 control points")
    # Output sample positions expressed in control-point index units.
    out_idx = torch.arange(n_out, dtype=dtype, device=device)
    t = out_idx * (n_ctrl - 1) / (n_out - 1)          # (n_out,) in [0, n_ctrl-1]
    ctrl_idx = torch.arange(n_ctrl, dtype=dtype, device=device)  # (n_ctrl,)
    d = t.unsqueeze(1) - ctrl_idx.unsqueeze(0)        # (n_out, n_ctrl) signed dist
    return _cubic_bspline_kernel(d)


def _cubic_bspline_kernel(x: torch.Tensor) -> torch.Tensor:
    """Approximating cubic B-spline kernel B3(x), support |x| < 2."""
    ax = x.abs()
    ax2 = ax * ax
    ax3 = ax2 * ax
    inner = (2.0 / 3.0) - ax2 + 0.5 * ax3                 # |x| < 1
    outer = ((2.0 - ax) ** 3) / 6.0                        # 1 <= |x| < 2
    w = torch.where(ax < 1.0, inner, torch.zeros_like(ax))
    w = torch.where((ax >= 1.0) & (ax < 2.0), outer, w)
    return w
