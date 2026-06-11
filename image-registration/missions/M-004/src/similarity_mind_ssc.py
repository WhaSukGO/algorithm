"""MIND-SSC-12 modality-independent descriptor for M-004 (T1<->T2 IR).

The single new ingredient M-004 adds over M-002: a similarity that survives a
broken intensity correspondence. SSD/NCC compare *intensities*; across T1<->T2
the white-matter/CSF intensities invert, so any intensity metric optimises to a
wrong minimum. MIND (Heinrich, MedIA 2012) sidesteps this by describing each
pixel through its *local self-similarity* -- a quantity that depends only on
local structure, not on the modality's intensity LUT. MIND-SSC (Heinrich, IEEE
TMI 2013) replaces MIND's centre-vs-neighbour patch distances with
neighbour-vs-neighbour ("self-similarity context") distances, which are more
robust and cheaper.

    mind_ssc(I, patch_radius=1, neigh_radius=2) -> (B, 12, H, W)
    mind_ssc_cost(a, b)                          -> scalar  (lower is better)

Both are fully ``torch.autograd``-differentiable with no in-place ops on tensors
that require grad, so the IC-LK / implicit-diff machinery (Steps 3/6) can plumb
gradients straight through. Image tensors are ``(B, 1, H, W)`` float; intensity
range is irrelevant by construction (that is the whole point of MIND).

------------------------------------------------------------------------
THE 12 EDGES (2D adaptation of Heinrich's 3D octahedral SSC)

Heinrich's 3D SSC takes the 6-connected neighbourhood (an octahedron) and forms
one descriptor channel per *edge* between two neighbours that lie a unit step
apart -- 12 such edges in 3D. 2D has no 12-edge octahedron, so we use the
direct 2D analogue that the B-003.card-8 synthesis specified as "6 face + 6
symmetric cross":

  * face group  = the 4 axis neighbours {(+s,0),(-s,0),(0,+s),(0,-s)};
                  the C(4,2)=6 unordered pairs are the 6 "face" edges.
  * cross group = the 4 diagonal neighbours {(+s,+s),(-s,-s),(+s,-s),(-s,+s)};
                  their C(4,2)=6 pairs are the 6 "symmetric cross" edges.

s (the neighbour offset magnitude) = ``neigh_radius // 2`` (>=1), so the default
``neigh_radius=2`` gives unit-step neighbours -- the canonical SSC spacing. Each
edge ``e=(p,q)`` yields a patch-SSD ``D_e(x) = sum_w (I(x+p+w) - I(x+q+w))^2``
over a (2*patch_radius+1)^2 window ``w``.

------------------------------------------------------------------------
THE THREE CI-KILLER TRAPS (verified here, not assumed -- see CLAUDE.md)

1. ``exp(-D/V)`` with ``V -> 0`` produces inf -> NaN gradient even if the
   *output* is clamped afterwards. We clamp ``V`` BEFORE the divide. The
   scale-aware floor ``eps = 1e-5 * var(I)`` is the regulariser; the absolute
   ``clamp(min=_ABS_EPS)`` is the pure NaN-guard for the degenerate flat patch
   where ``var(I) == 0`` (gradcheck would NOT catch this -- it perturbs around
   non-flat points, hence the dedicated flat-region test in tests/).

2. The 12 edges are batched with a grouped ``conv2d`` over a 12-channel stack
   (``groups=12``). Step 2 splits the (k,k) box into two 1D grouped convs
   (``(12,1,1,k)`` row then ``(12,1,k,1)`` col) -- a uniform box is exactly
   separable, so the output is bit-identical to the single-(k,k) iter-1 form.
   Off-by-one here silently computes 12 identical SSDs; the
   ``test_twelve_channels_distinct`` test guards it.

3. We never resample here, so there is no ``align_corners`` to get wrong inside
   this module -- but the descriptor is rebuilt on each warped image by the
   caller, which DOES warp with ``shared/warp.py`` (align_corners=True). Keeping
   warp out of this file keeps the 0.5px-offset trap localised to the warp.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Absolute NaN-guard floor for the variance denominator. Only ever active on a
# perfectly flat patch (var(I)==0), where the scale-aware eps = 1e-5*var(I)
# collapses to 0. ~4 orders of magnitude below any real D, so it never perturbs
# a genuine comparison; it exists solely so exp(-D/V) stays finite. See trap #1.
_ABS_EPS = 1e-8

# The scale-aware variance floor coefficient (hard_constraint: eps = 1e-5*var(I),
# evaluated per-call so it is naturally per-pyramid-level when the caller rebuilds
# the descriptor at each level).
_EPS_SCALE = 1e-5

# Lower clamp on the descriptor so log/ratio downstream stays finite; upper clamp
# is the analytic bound (D,V >= 0 => exp(-D/V) <= 1).
_MIND_FLOOR = 1e-8


def mind_ssc(
    I: torch.Tensor,
    patch_radius: int = 1,
    neigh_radius: int = 2,
) -> torch.Tensor:
    """MIND-SSC-12 descriptor of ``I``.

    Parameters
    ----------
    I : (B, 1, H, W) tensor. Any intensity range; either may require grad.
    patch_radius : half-width ``P`` of the patch-SSD window (window = 2P+1).
    neigh_radius : diameter of the SSC neighbourhood; the neighbour offset
        magnitude is ``s = max(1, neigh_radius // 2)``.

    Returns
    -------
    (B, 12, H, W) tensor in ``(_MIND_FLOOR, 1.0]`` -- 12 self-similarity
    channels, one per SSC edge (see module docstring for the edge set).
    """
    if I.dim() != 4 or I.shape[1] != 1:
        raise ValueError(f"I must be (B,1,H,W), got {tuple(I.shape)}")
    if patch_radius < 0:
        raise ValueError("patch_radius must be >= 0")

    P = patch_radius
    s = max(1, neigh_radius // 2)
    edges = _ssc_offsets(s)  # list of 12 ((py,px),(qy,qx))

    # --- per-edge squared difference of the two shifted images -------------
    sqstack = _edge_sqdiffs(I, edges, s)  # (B,12,H,W)

    # --- patch-SSD per edge via a SEPARABLE grouped box conv (trap #2) ------
    # Step 2 fusion: the (k,k) box patch is summed as a 1xk row conv then a kx1
    # col conv, grouped over the 12 edges. A uniform box is exactly separable so
    # D is bit-for-bit the iter-1 single-(k,k)-conv result (gradcheck stays
    # green), but the cost drops from k*k to 2*k mults/pixel and from one conv
    # launch per edge (the unfused baseline) to two grouped launches total.
    D = _patch_ssd_separable(sqstack, P)  # (B,12,H,W) patch-SSD per edge

    # --- variance estimate + scale-aware floor, CLAMPED BEFORE the div ------
    # (trap #1: the inf->NaN trap lives here, not in the exp.)
    V = D.mean(dim=1, keepdim=True)                       # (B,1,H,W)
    eps = _EPS_SCALE * I.var(unbiased=False)              # scale-aware, per-call
    V = (V + eps).clamp(min=_ABS_EPS)                     # <-- before the divide

    mind = torch.exp(-D / V).clamp(min=_MIND_FLOOR, max=1.0)
    return mind


def mind_ssc_cost(
    a: torch.Tensor,
    b: torch.Tensor,
    patch_radius: int = 1,
    neigh_radius: int = 2,
) -> torch.Tensor:
    """Lower-is-better cost: channel-summed SSD between the two descriptors.

    This is the MIND-SSC *residual* energy the IC-LK / implicit-diff solver
    minimises (Steps 3/6). Reduced via :func:`_compensated_sum` so the metric
    inherits the float64-accumulation accuracy guarantee SSD/NCC have in
    ``shared/similarity.py`` (Step 2 tightens the reduction further).
    """
    if a.shape != b.shape:
        raise ValueError(
            f"mind_ssc_cost operands must share shape, got "
            f"{tuple(a.shape)} vs {tuple(b.shape)}"
        )
    da = mind_ssc(a, patch_radius, neigh_radius)
    db = mind_ssc(b, patch_radius, neigh_radius)
    r = da - db
    return _compensated_sum(r * r)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ssc_offsets(s: int):
    """The 12 SSC edges as ((py,px),(qy,qx)) pairs: 6 face + 6 cross.

    See the module docstring for the derivation. Returned as a plain Python list
    of int tuples (static -- no grad), so the differentiable dependence on the
    image comes only from the subsequent shifts/convs.
    """
    face = [(s, 0), (-s, 0), (0, s), (0, -s)]
    cross = [(s, s), (-s, -s), (s, -s), (-s, s)]
    edges = []
    for group in (face, cross):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                edges.append((group[i], group[j]))
    assert len(edges) == 12, f"expected 12 SSC edges, built {len(edges)}"
    return edges


def _edge_sqdiffs(I: torch.Tensor, edges, s: int) -> torch.Tensor:
    """Stack the per-edge squared differences into ``(B, len(edges), H, W)``.

    Pad once by the neighbour offset ``s`` (replicate, so the border is *defined*
    rather than fabricated by zeros -- zeros would invent structure the patch SSD
    then ``exp``-weights), then for each SSC edge ``((py,px),(qy,qx))`` form the
    map ``(I_shift_p - I_shift_q)^2``. No spatial reduction yet -- that is the
    patch SSD applied next by :func:`_patch_ssd_separable`.
    """
    _, _, h, w = I.shape
    m = s
    Ipad = F.pad(I, (m, m, m, m), mode="replicate")  # (B,1,H+2m,W+2m)
    sqdiffs = []
    for (py, px), (qy, qx) in edges:
        sp = Ipad[..., m + py : m + py + h, m + px : m + px + w]
        sq = Ipad[..., m + qy : m + qy + h, m + qx : m + qx + w]
        d = sp - sq
        sqdiffs.append(d * d)
    return torch.cat(sqdiffs, dim=1)


def _patch_ssd_separable(sqstack: torch.Tensor, P: int) -> torch.Tensor:
    """Box patch-SSD via two 1D grouped convolutions -- the fused production path.

    A uniform ``(2P+1) x (2P+1)`` box is the outer product of two length-``2P+1``
    unit vectors, so summing it as a ``1xk`` row conv followed by a ``kx1`` col
    conv is *exactly* the single ``(k,k)`` conv (Step-1 iter-1 form): identical
    output, ``2k`` mults/pixel instead of ``k*k``, and grouped over the channels
    so it is one fused kernel per direction rather than one conv per edge.
    Replicate padding matches :func:`_edge_sqdiffs` so the window never sees a
    fabricated zero. Step 2 deliberately keeps the *uniform* box (not a Gaussian
    patch): the box is exactly separable, which is what preserves the green
    float64 gradcheck -- swapping in Gaussian weights would change the descriptor
    values and force a re-derivation of the inversion-robustness threshold.
    """
    if P <= 0:
        return sqstack
    k = 2 * P + 1
    c = sqstack.shape[1]
    row = torch.ones((c, 1, 1, k), dtype=sqstack.dtype, device=sqstack.device)
    col = torch.ones((c, 1, k, 1), dtype=sqstack.dtype, device=sqstack.device)
    x = F.pad(sqstack, (P, P, P, P), mode="replicate")
    x = F.conv2d(x, row, groups=c)
    x = F.conv2d(x, col, groups=c)
    return x


def _patch_ssd_unfused(sqstack: torch.Tensor, P: int) -> torch.Tensor:
    """Unfused reference: one full ``(k,k)`` conv per channel, no grouping.

    The "naive" baseline the Step-2 perf test measures against -- the first-pass
    implementation before grouping the edges and exploiting box separability. It
    is mathematically identical to :func:`_patch_ssd_separable` (both are the
    same box sum), so it doubles as the correctness oracle for the fused path.
    Kept in ``src/`` (not the test file) so the production module owns both the
    fast path and its reference.
    """
    if P <= 0:
        return sqstack
    k = 2 * P + 1
    c = sqstack.shape[1]
    box = torch.ones((1, 1, k, k), dtype=sqstack.dtype, device=sqstack.device)
    chans = []
    for ch in range(c):
        xc = F.pad(sqstack[:, ch : ch + 1], (P, P, P, P), mode="replicate")
        chans.append(F.conv2d(xc, box))
    return torch.cat(chans, dim=1)


def _compensated_sum(x: torch.Tensor) -> torch.Tensor:
    """Accumulation-error-free reduction (float64 accumulate, cast back).

    Same reasoning as ``shared/similarity.py._compensated_sum`` (Higham 2002
    §4.3): a higher-precision accumulator is the simplest provably-accurate
    compensated sum, and it stays fully vectorised + differentiable.

    Step 2 decision (reviewed, deliberately unchanged): this IS the shared
    reduction reused verbatim, so MIND-SSC inherits the same float64-accumulate
    accuracy floor SSD/NCC have -- that is what "Kahan-compensated SSD reduction
    (reuse shared/similarity.py pattern)" in the plan means. We do NOT add a
    literal Kahan loop (sequential -> unrolls the autograd graph over ~10^4
    steps) nor a Python-level 32x32 tiled/halo stream: in the torch-op execution
    model manual tiling adds interpreter + per-tile launch overhead with no L1
    benefit (torch conv/sum already block internally), so it would be slower, not
    faster. The cache-tiling win the plan envisaged only materialises inside a
    fused C++/CUDA kernel -- out of scope for the CPU-only autograd path.
    """
    return x.to(torch.float64).sum().to(x.dtype)
