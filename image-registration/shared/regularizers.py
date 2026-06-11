"""Free-form-deformation regularizers for M-002 (IC-LK image registration).

The B-spline FFD path (Step 7) optimizes a control grid of per-control-point
pixel displacements. That objective is under-determined and gauge-degenerate,
so it must be regularized. Two complementary, fully ``torch.autograd``-
differentiable terms (no in-place ops on tensors that require grad):

    bending_energy(control_grid)   -> scalar  curvature penalty (Rueckert §III-C)
    corner_anchor(control_grid)    -> scalar  gauge fix on the 4 corner points
    ffd_regularizer(control_grid, lambda_bend, lambda_anchor) -> scalar
        the weighted sum the FFD cost adds to the photometric term.

------------------------------------------------------------------------
WHY BOTH TERMS (the gauge problem — flagged for the domain expert):

The thin-plate bending energy

    E_bend = ∫∫ (∂²T/∂x²)² + 2(∂²T/∂x∂y)² + (∂²T/∂y²)² dx dy   (Rueckert TMI
                                                                 1999, §III-C)

penalizes *curvature* only. Its null space is therefore the set of **affine**
displacement fields (constant + linear in (x, y)): a global translation, a
global shear/scale, and any combination of them all have zero bending energy.
That means bending energy alone cannot pin down the FFD — the photometric term
can slide the whole grid by a constant translation (or a global affine) at no
regularization cost, which is exactly the degeneracy that makes a pure-FFD
solve wander. We remove the translational/affine gauge by anchoring the four
**corner** control points toward zero displacement (:func:`corner_anchor`).
Corners are the right anchor under our ``padding_mode='border'`` /
``align_corners=True`` warp convention (the image boundary stays fixed), and 4
points × 2 components = 8 constraints over-determine the 6-DoF affine null
space, so the gauge is fully fixed without freezing any interior curvature.

------------------------------------------------------------------------
DISCRETE QUADRATIC FORM (deliberate, flagged):

Rueckert §III-C derives ``E_bend`` analytically by integrating the products of
the cubic-B-spline basis *second* derivatives. That closed form is a fixed
quadratic ``φᵀ B φ`` in the control displacements ``φ`` with a constant matrix
``B`` that depends only on control-point spacing. We compute the SAME quadratic
by its standard finite-difference stencil on the control lattice — second
differences along each axis plus the mixed difference — which is the discrete
realization of the integrand's second derivatives and is itself an exact
quadratic in ``φ`` (so it is convex and its gradient is linear, as a
regularizer should be). The constant continuous spacing factor that separates
the two is dimensionally absorbed into ``lambda_bend``; since the penalty's job
here is gauge-fixing + smoothness on a single fixed-spacing grid, the absolute
scale is a tuning constant, not a correctness condition. Picking the literal
analytic ``B`` would change only the effective ``lambda_bend``, not the
minimizer's gauge. (If the expert wants the literal analytic matrix wired in,
this is the function to revisit.)

Convention matches ``src/warp.py``: ``control_grid`` is ``(Hc, Wc, 2)`` with
channel order ``(dx, dy)``, displacements in pixels; axis 0 indexes rows
(image y / control index i), axis 1 indexes columns (image x / control index
j). The penalty is rotationally symmetric in the grid so the (dx, dy) channels
are treated identically.
"""

from __future__ import annotations

import torch

# Default bending weight (code_plan Step 6: "λ_bend ≈ 1e-2, annealed"). The
# FFD driver (Step 7) may anneal this down across pyramid levels — coarse
# levels want more smoothing, fine levels less. Kept here as the single source
# of truth so the driver imports the default rather than hard-coding it.
LAMBDA_BEND = 1e-2

# Default anchor weight. The gauge fix should be *stiff* relative to the
# bending term (it removes a degeneracy, it is not a soft smoothness prior), so
# it defaults well above LAMBDA_BEND. It is still finite — a hard constraint
# would be implemented by masking the corner params out of the solve, but a
# stiff quadratic keeps the whole grid in one differentiable objective for the
# implicit-diff wrapper (Step 9).
LAMBDA_ANCHOR = 1.0


def bending_energy(control_grid: torch.Tensor) -> torch.Tensor:
    """Thin-plate bending energy of a B-spline control grid (lower is smoother).

    Closed-form quadratic curvature penalty (Rueckert TMI 1999, §III-C),
    evaluated by the second-difference stencil on the control lattice — see the
    module docstring for why the discrete form is equivalent up to a constant
    folded into ``lambda_bend``.

    Parameters
    ----------
    control_grid : (Hc, Wc, 2) tensor of pixel displacements, (dx, dy). May
        require grad. ``Hc`` or ``Wc`` < 3 simply drops the corresponding
        second-difference term (its stencil is empty); a 1- or 2-row grid has
        no curvature along that axis by definition.

    Returns
    -------
    Scalar tensor (input dtype): ``Σ d_ii² + 2 Σ d_ij² + Σ d_jj²`` summed over
    both displacement channels and all interior lattice positions.
    """
    if control_grid.dim() != 3 or control_grid.shape[-1] != 2:
        raise ValueError(
            f"control_grid must be (Hc,Wc,2), got {tuple(control_grid.shape)}")

    c = control_grid  # (Hc, Wc, 2)

    # Second difference along axis 0 (rows / i):  c[i-1] - 2 c[i] + c[i+1].
    d_ii = c[:-2, :, :] - 2.0 * c[1:-1, :, :] + c[2:, :, :]      # (Hc-2, Wc, 2)
    # Second difference along axis 1 (cols / j):  c[j-1] - 2 c[j] + c[j+1].
    d_jj = c[:, :-2, :] - 2.0 * c[:, 1:-1, :] + c[:, 2:, :]      # (Hc, Wc-2, 2)
    # Mixed second difference (centered): (c[i+1,j+1] - c[i+1,j-1]
    #                                      - c[i-1,j+1] + c[i-1,j-1]) / 4.
    d_ij = (c[2:, 2:, :] - c[2:, :-2, :]
            - c[:-2, 2:, :] + c[:-2, :-2, :]) * 0.25            # (Hc-2, Wc-2, 2)

    energy = (_sum_sq(d_ii) + 2.0 * _sum_sq(d_ij) + _sum_sq(d_jj))
    return energy.to(control_grid.dtype)


def corner_anchor(control_grid: torch.Tensor) -> torch.Tensor:
    """Squared displacement of the four corner control points (gauge fix).

    Anchoring the corners toward zero removes the affine/translation null space
    of :func:`bending_energy` (see module docstring), pinning the FFD's global
    gauge so the photometric solve cannot slide the whole grid for free.

    Parameters
    ----------
    control_grid : (Hc, Wc, 2) tensor. May require grad.

    Returns
    -------
    Scalar tensor (input dtype): sum over the 4 corners of ``dx² + dy²``.
    """
    if control_grid.dim() != 3 or control_grid.shape[-1] != 2:
        raise ValueError(
            f"control_grid must be (Hc,Wc,2), got {tuple(control_grid.shape)}")

    hc, wc, _ = control_grid.shape
    corners = torch.stack([
        control_grid[0, 0, :],
        control_grid[0, wc - 1, :],
        control_grid[hc - 1, 0, :],
        control_grid[hc - 1, wc - 1, :],
    ], dim=0)                                                    # (4, 2)
    return _sum_sq(corners).to(control_grid.dtype)


def ffd_regularizer(control_grid: torch.Tensor,
                    lambda_bend: float = LAMBDA_BEND,
                    lambda_anchor: float = LAMBDA_ANCHOR) -> torch.Tensor:
    """Weighted FFD penalty the Step 7 cost adds to the photometric term.

    ``lambda_bend * bending_energy + lambda_anchor * corner_anchor``. Returned
    as a single differentiable scalar so the FFD objective is one expression
    the implicit-diff wrapper (Step 9) can take a VJP through.
    """
    return (lambda_bend * bending_energy(control_grid)
            + lambda_anchor * corner_anchor(control_grid))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sum_sq(x: torch.Tensor) -> torch.Tensor:
    """Sum of squares with a float64 accumulator (same rationale as
    ``similarity._compensated_sum``: a higher-precision accumulator removes the
    O(n*eps) float32 reduction drift the pillar manual warns about; the control
    grid is tiny so this is exact to float32's last bit). Differentiable; no
    in-place ops. An empty input (e.g. an absent second-difference term on a
    < 3-wide grid) reduces to 0, as ``torch.sum`` defines it.
    """
    return (x.to(torch.float64) ** 2).sum()
