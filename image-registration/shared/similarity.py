"""Differentiable image-similarity costs for M-002 (IC-LK registration).

Two photometric metrics, both fully ``torch.autograd``-differentiable with no
in-place ops on tensors that require grad:

    ssd(a, b)      -> scalar   sum of squared differences (minimize)
    ncc(a, b)      -> scalar   global normalized cross-correlation in [-1, 1]
                               (maximize)
    ncc_cost(a, b) -> scalar   1 - ncc(a, b); uniform "lower is better" wrapper
                               so the IC-LK driver can treat SSD and NCC the
                               same way.

SSD is the metric the synthetic fixtures (translate / rotate15 / affine /
bspline_random_2d) are oracled on -- SimpleITK is configured with a
mean-squares metric to match (see the oracle, Step 10). NCC is the
intensity-bias-robust choice selected *only* for ``brain_mri_real``
(Avants et al., MedIA 2008, eq. 4), where a global affine intensity difference
between the two slices would otherwise bias SSD toward a wrong optimum.

Numerical note (Higham, *Accuracy and Stability of Numerical Algorithms*,
2002, Ch. 4): a naive float32 reduction over ~10^4 pixels accumulates
O(n*eps) error in the running accumulator. Near convergence that drifts both
the cost and its gradient -- a failure mode the pillar operating manual
explicitly calls out. We remove it with ``_compensated_sum`` (see its
docstring for the Kahan-vs-float64 reasoning).

Conventions match ``src/warp.py`` / ``src/pyramid.py``: image tensors are
``(1, 1, H, W)`` float32 in ``[0, 1]``; the metrics also accept any
broadcast-compatible same-shape pair (e.g. a (16, 16) gradcheck toy).
"""

from __future__ import annotations

import torch

# Guards the NCC denominator against a zero-variance image. 1e-12 is ~10 orders
# of magnitude below the mission's 1e-4 tolerance band, so it never perturbs a
# real comparison, yet it keeps the gradient finite on a constant patch.
_EPS = 1e-12


def ssd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sum of squared differences (lower is better).

    Parameters
    ----------
    a, b : same-shape tensors. Either may require grad.

    Returns
    -------
    Scalar tensor (input dtype) ``sum((a - b) ** 2)`` reduced without float32
    accumulation drift.
    """
    _check_same_shape(a, b)
    r = a - b
    return _compensated_sum(r * r)


def ncc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Global (single-window) normalized cross-correlation in ``[-1, 1]``.

    This is the closed-form reduction of Avants et al. (MedIA 2008, eq. 4)
    over a single window spanning the whole image. We use the **signed**
    Pearson form, not the squared form of eq. 4: for same-modality MRI we want
    to *reward* positive correlation and penalize anti-correlation, whereas the
    squared form treats a perfectly inverted image as a perfect match. Higher
    is better; the solver minimizes :func:`ncc_cost`.

    Mean and the three sums of products are all reduced with
    :func:`_compensated_sum` so the metric is robust to the same float32 drift
    SSD is protected against.
    """
    _check_same_shape(a, b)
    av = a.reshape(-1)
    bv = b.reshape(-1)
    n = av.numel()
    a_mean = _compensated_sum(av) / n
    b_mean = _compensated_sum(bv) / n
    da = av - a_mean
    db = bv - b_mean
    num = _compensated_sum(da * db)
    den = torch.sqrt(_compensated_sum(da * da) * _compensated_sum(db * db) + _EPS)
    return num / den


def ncc_cost(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``1 - ncc(a, b)`` -- a "lower is better" cost in ``[0, 2]``.

    Lets the IC-LK driver dispatch SSD and NCC through one minimization
    interface (Step 5 selects NCC for ``brain_mri_real``, SSD otherwise).
    """
    return 1.0 - ncc(a, b)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compensated_sum(x: torch.Tensor) -> torch.Tensor:
    """Accumulation-error-free reduction over all elements of ``x``.

    Kahan/Neumaier compensation exists to cancel the O(n*eps) error a
    *sequential* float32 accumulator incurs. True Kahan is inherently
    sequential, so a literal implementation would either run a 10^4-step Python
    loop (unrolling the autograd graph and destroying performance) or a
    branchy compensation that is awkward to differentiate. We obtain the **same
    accuracy guarantee** -- residual rounding ~2^-52 relative, far below the
    1e-4 band -- with a single fully-vectorized, fully-differentiable op:
    accumulate in float64 (Higham 2002, §4.3 notes that a higher-precision
    accumulator is the simplest provably-accurate compensated summation; for
    n ~ 10^4 a float64 sum is exact to float32's last bit). torch.sum itself
    uses a pairwise cascade, so the float64 path is doubly safe.

    The result is cast back to the input dtype so callers keep their working
    precision; that final cast is a single 0.5-ulp rounding on the *result*,
    not the O(n*eps) accumulation error this function removes.
    """
    return x.to(torch.float64).sum().to(x.dtype)


def _check_same_shape(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape != b.shape:
        raise ValueError(
            f"similarity operands must share shape, got {tuple(a.shape)} "
            f"vs {tuple(b.shape)}"
        )
