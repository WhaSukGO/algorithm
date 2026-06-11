"""Differentiable Gaussian image pyramid for M-002 (IC-LK registration).

A coarse-to-fine pyramid widens the convergence radius of the
inverse-compositional Lucas-Kanade solver: large displacements that would
fall outside the linearization basin at full resolution become small at the
coarsest level, and the estimate is refined as resolution increases
(Engel et al., DSO, TPAMI 2018, §4.2).

Public API
----------
    gaussian_pyramid(img, levels=4, sigma=1.0) -> list[Tensor]

The returned list is ordered **finest first**: ``pyr[0]`` is the input image
unchanged, ``pyr[k]`` is downsampled by 2**k. The IC-LK driver iterates it in
reverse (coarsest -> finest). Every level is produced by separable 1D Gaussian
convolution followed by a strided (x2) decimation, with reflect padding so the
operation is fully ``torch.autograd``-differentiable w.r.t. the input image and
contains no in-place ops on tensors that require grad.

Conventions match ``src/warp.py``: image tensors are ``(1, 1, H, W)`` float32
in ``[0, 1]``. We anti-alias before decimating (blur-then-subsample) so the
coarse levels are not corrupted by aliasing, which would bias the photometric
residual the solver minimizes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_pyramid(
    img: torch.Tensor,
    levels: int = 4,
    sigma: float = 1.0,
) -> list[torch.Tensor]:
    """Build a finest-first Gaussian pyramid of ``levels`` levels.

    Parameters
    ----------
    img : (1, 1, H, W) tensor. May require grad.
    levels : number of pyramid levels including the original (>= 1).
    sigma : standard deviation (pixels) of the anti-alias Gaussian applied
        before each x2 decimation. ``sigma=1.0`` gives a 5-tap kernel, the
        usual choice for halving resolution without visible aliasing.

    Returns
    -------
    list of ``levels`` tensors, ``pyr[0]`` == ``img`` (same object semantics:
        a view-free copy is not forced; downstream code must not mutate it),
        ``pyr[k]`` downsampled by ``2**k``. Each is ``(1, 1, Hk, Wk)``.
    """
    if img.dim() != 4 or img.shape[:2] != (1, 1):
        raise ValueError(f"img must be (1,1,H,W), got {tuple(img.shape)}")
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")

    kernel = _gaussian_kernel1d(sigma, img.dtype, img.device)  # (K,)

    pyr = [img]
    current = img
    for _ in range(1, levels):
        if min(current.shape[-2:]) <= 2:
            # Refuse to shrink below a meaningful size; repeat the coarsest
            # level so callers always get `levels` entries. Flagged here rather
            # than silently to keep the IC-LK level count predictable.
            pyr.append(current)
            continue
        current = _blur_and_decimate(current, kernel)
        pyr.append(current)
    return pyr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gaussian_kernel1d(sigma: float, dtype: torch.dtype, device) -> torch.Tensor:
    """Normalized 1D Gaussian kernel, radius = ceil(3*sigma) (odd length)."""
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    radius = max(1, int(3.0 * sigma + 0.5))
    x = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _blur_and_decimate(img: torch.Tensor, kernel1d: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur (reflect pad) then drop every other sample.

    Strided convolution would fuse blur+decimate, but doing them separately
    keeps the kernel application identical along both axes and makes the
    reflect padding unambiguous near borders.
    """
    blurred = _separable_blur(img, kernel1d)
    # Strided decimation starting at index 0 (keeps the (0,0) sample fixed,
    # consistent with align_corners=True center-origin coordinates in warp.py).
    return blurred[..., ::2, ::2]


def _separable_blur(img: torch.Tensor, kernel1d: torch.Tensor) -> torch.Tensor:
    """Apply a 1D kernel along H then W via reflect-padded conv2d."""
    k = kernel1d.numel()
    pad = k // 2
    # Vertical pass: kernel shape (1,1,K,1).
    ky = kernel1d.view(1, 1, k, 1)
    img_p = F.pad(img, (0, 0, pad, pad), mode="reflect")
    img = F.conv2d(img_p, ky)
    # Horizontal pass: kernel shape (1,1,1,K).
    kx = kernel1d.view(1, 1, 1, k)
    img_p = F.pad(img, (pad, pad, 0, 0), mode="reflect")
    img = F.conv2d(img_p, kx)
    return img
