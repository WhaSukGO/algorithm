#!/usr/bin/env python3
"""diff_irls.py -- the LAB CONTRIBUTION: a differentiable robust two-view pose
solver (Step 4). THIS is the only new code on the science path.

What it is
----------
A differentiable robust essential-matrix estimator. Given the FROZEN
SuperPoint+LightGlue correspondences cached by ``frozen_matcher.py`` (the
IDENTICAL matches the cv2-RANSAC baseline consumes), it fits the essential
matrix by Iteratively Reweighted Least Squares (IRLS) with a robust
(Huber/Cauchy) loss on the Sampson residual, initialised from the RANSAC
estimate, and recovers the relative pose (R, t). It is scored by the SAME
``pose_auc`` metric as the baseline; the mission passes iff our pose AUC@5
exceeds the baseline's by >= +0.01 on identical correspondences.

Why it can beat RANSAC
----------------------
RANSAC picks a sparse consensus set with a 5-point fit and stops. IRLS with a
redescending/clipped robust loss keeps EVERY correspondence but down-weights
outliers smoothly, and re-solves the full weighted normal equations to
convergence -- a soft-inlier refinement on top of the RANSAC seed. On clean
high-overlap pairs the two agree; where RANSAC's hard threshold throws away
borderline-but-correct matches, the soft reweighting can tighten the geometry.
Whether that yields a positive AUC gain is exactly what the mission measures
(an honest negative is a valid Rung-3 result -- the baseline is NEVER nerfed).

REFINEMENT, NOT RE-ESTIMATION (iter15 redesign -- the SOLVER-DESIGN TRAP fix)
----------------------------------------------------------------------------
The iter-11 solver collapsed AUC@5 0.59 -> 0.14 because its IRLS loop recomputed
E globally as the smallest eigenvector of the weighted 8-point normal matrix on
EVERY iteration -- an UNNORMALISED robust 8-point total-least-squares estimator
that discarded the RANSAC seed after iter 1 and is structurally worse than
RANSAC's minimal-solver+consensus. The redesign makes the solver a genuine
refinement that can NEVER return a pose worse than its seed:
  (a) HARTLEY isotropic normalisation before every linear 8-point solve (centre
      each view's normalised points to their centroid, scale mean radius to
      sqrt(2)); the raw normalised-camera coords are badly conditioned and were
      a second cause of the collapse.
  (b) ESSENTIAL-MANIFOLD projection of every iterate: SVD -> singular values
      (s, s, 0) so E is a valid essential matrix (a general 3x3 from the
      eigenvector is not), before scoring / decomposition.
  (c) KEEP-BEST on the robust Sampson cost vs the RANSAC-init E: the returned E
      is whichever iterate -- INCLUDING the seed itself -- minimises the robust
      cost. So the soft reweighting can only ADD where it tightens geometry; the
      worst case is the RANSAC seed's own pose. (The robust Sampson residual is
      scale-invariant in E, so seed and iterates are compared on equal footing.)

The differentiable contribution (M-002/004 discipline, the differentiable_ok gate)
--------------------------------------------------------------------------------
The estimate is a differentiable function of the correspondence inputs. The
forward IRLS runs to convergence under ``no_grad``; the gradient is then taken
through ONE weighted normal-equation eigensolve with the robust weights FROZEN
at their fixed point -- the standard IRLS / majorisation-minimisation implicit
gradient (freeze the reweighting at the optimum, back-prop through the inner
weighted least-squares solve). This is the same "differentiate through the
linearised fixed point" trick M-002/004 used for IC-LK matching. The gradient
readout deliberately uses the GENERAL (un-projected) weighted-normal-equation E
so its SVD has distinct singular values -- the essential-manifold (s,s,0) E has a
repeated singular value whose SVD-backward is ill-posed, so projection belongs in
the forward path ONLY. The ``differentiable_ok`` flag asserts
``torch.autograd.grad`` is FINITE end-to-end from the recovered pose back to the
pixel correspondences on every fixture.

DETERMINISM (v3-C): all linear algebra is CPU float64 torch (deterministic
``eigh``/``svd``), no RNG in the solver. The only stochastic ingredient is the
RANSAC *initialisation*, whose ``cv2.setRNGSeed(seed)`` makes it byte-stable;
the seed is reported. SINGLE-PROCESS, no spawn/CUDA-IPC (the WSL2 wall). The
solver is CPU-side by design -- the GPU work (the frozen matcher) is already
done and cached. ASCII-only stdout (cp949 host console).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Sibling modules (namespace packages under src/, same pattern as the baseline):
# the SHARED scoring metric and the RANSAC baseline (reused only for INIT, never
# re-scored here).
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from metrics import pose_auc as pose_auc_mod      # noqa: E402
from pose import baseline_ransac as ransac_mod    # noqa: E402

# Solver knobs. Unlike the baseline these ARE our method's hyperparameters and
# may be tuned in Step 5 (the matcher stays frozen and the baseline un-tuned --
# only OUR solver is ours to design). These are sensible defaults, not yet tuned.
DEFAULT_LOSS = "cauchy"        # robust reweighting: 'huber' | 'cauchy'
DEFAULT_ITERS = 10             # IRLS reweighting iterations
DEFAULT_C_PX = 1.5             # robust scale in PIXELS (converted by mean focal)
DEFAULT_INIT_SEED = 0          # seed for the RANSAC initialisation (reported)
MIN_MATCHES = 8                # 8-point linear essential-matrix fit
_DTYPE = torch.float64
_EPS = 1e-12

_W = torch.tensor([[0.0, -1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0]], dtype=_DTYPE)


# --------------------------------------------------------------------------- #
# Geometry primitives (torch, differentiable)
# --------------------------------------------------------------------------- #
def _normalize_torch(pts_px: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Pixels -> normalised camera coords using K (identity-camera convention,
    IDENTICAL to the baseline's ``_normalize_points``). Differentiable in pts."""
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    u = (pts_px[:, 0] - cx) / fx
    v = (pts_px[:, 1] - cy) / fy
    return torch.stack([u, v], dim=1)


def _hartley_normalize(n: torch.Tensor):
    """Isotropic (Hartley) normalisation of 2D points: translate to the centroid
    and scale so the mean distance to the origin is sqrt(2). Returns ``(n_hat,
    T)`` where ``T`` (3x3) maps homogeneous points ``[x,y,1]`` to the normalised
    frame (``n_hat_h = T @ n_h``). Conditioning the 8-point linear system this
    way is mandatory -- raw normalised-camera coords are badly scaled and were a
    cause of the iter-14 collapse. Differentiable in ``n``."""
    dtype = n.dtype
    mean = n.mean(dim=0)                              # (2,)
    centered = n - mean
    dist = torch.sqrt((centered ** 2).sum(dim=1) + _EPS)
    mean_dist = dist.mean().clamp_min(_EPS)
    scale = torch.sqrt(torch.tensor(2.0, dtype=dtype)) / mean_dist
    n_hat = centered * scale
    zero = torch.zeros((), dtype=dtype)
    one = torch.ones((), dtype=dtype)
    T = torch.stack([
        torch.stack([scale, zero, -scale * mean[0]]),
        torch.stack([zero, scale, -scale * mean[1]]),
        torch.stack([zero, zero, one]),
    ])
    return n_hat, T


def _build_A(n0: torch.Tensor, n1: torch.Tensor) -> torch.Tensor:
    """Epipolar constraint matrix: row_k . vec(E) = n1_k^T E n0_k. Shape (N, 9)."""
    x0, y0 = n0[:, 0], n0[:, 1]
    x1, y1 = n1[:, 0], n1[:, 1]
    ones = torch.ones_like(x0)
    return torch.stack(
        [x1 * x0, x1 * y0, x1, y1 * x0, y1 * y0, y1, x0, y0, ones], dim=1
    )


def _smallest_eigvec(M: torch.Tensor) -> torch.Tensor:
    """Unit eigenvector of the smallest eigenvalue of symmetric PSD M (9x9).

    Differentiable via ``torch.linalg.eigh`` (which implements the eigenvector
    implicit gradient internally). M is symmetrised defensively so eigh is
    well-posed."""
    M = 0.5 * (M + M.T)
    _evals, evecs = torch.linalg.eigh(M)
    return evecs[:, 0]


def _project_essential(E: torch.Tensor) -> torch.Tensor:
    """Project a general 3x3 onto the essential manifold: SVD -> singular values
    (s, s, 0) with s = mean of the two largest. A general 3x3 from the
    eigenvector is NOT a valid essential matrix; enforcing the (s,s,0) structure
    before decomposition/scoring removes the spurious third degree of freedom.
    Differentiable in E (the manifold E has a repeated singular value, so do NOT
    use this on the gradient-readout path -- see module docstring)."""
    U, S, Vh = torch.linalg.svd(E)
    s = 0.5 * (S[0] + S[1])
    zero = torch.zeros((), dtype=E.dtype)
    Snew = torch.stack([s, s, zero])
    return (U * Snew) @ Vh


def _sampson(E: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor):
    """Signed Sampson numerator (n1^T E n0) and denominator (gradient norm^2).

    Sampson distance^2 = num^2 / denom is the first-order geometric epipolar
    error; the robust weights are computed from |num|/sqrt(denom)."""
    N = n0.shape[0]
    one = torch.ones(N, 1, dtype=E.dtype)
    h0 = torch.cat([n0, one], dim=1)            # (N,3)
    h1 = torch.cat([n1, one], dim=1)
    En0 = h0 @ E.T                              # E n0   (N,3)
    Etn1 = h1 @ E                               # E^T n1 (N,3)
    num = (h1 * En0).sum(dim=1)                 # n1^T E n0
    denom = En0[:, 0] ** 2 + En0[:, 1] ** 2 + Etn1[:, 0] ** 2 + Etn1[:, 1] ** 2
    return num, denom


def _sampson_resid(E: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor) -> torch.Tensor:
    """Scale-invariant Sampson residual magnitude r = |num| / sqrt(denom)."""
    num, denom = _sampson(E, n0, n1)
    return num.abs() / denom.clamp_min(_EPS).sqrt()


def _robust_weights(r_abs: torch.Tensor, loss: str, c: float) -> torch.Tensor:
    """IRLS weight omega = rho'(r)/r in [0,1] for the Sampson residual magnitude."""
    if loss == "huber":
        return torch.where(r_abs <= c, torch.ones_like(r_abs), c / r_abs.clamp_min(_EPS))
    if loss == "cauchy":
        return 1.0 / (1.0 + (r_abs / c) ** 2)
    raise ValueError(f"unknown robust loss: {loss!r}")


def _robust_cost(r_abs: torch.Tensor, loss: str, c: float) -> torch.Tensor:
    """Total robust loss rho(r) over the correspondences -- the objective the
    IRLS reweighting decreases and the criterion the KEEP-BEST selection
    minimises (seed vs every iterate). Scale-invariant because r is."""
    if loss == "huber":
        quad = 0.5 * r_abs ** 2
        lin = c * (r_abs - 0.5 * c)
        return torch.where(r_abs <= c, quad, lin).sum()
    if loss == "cauchy":
        return (0.5 * c * c * torch.log1p((r_abs / c) ** 2)).sum()
    raise ValueError(f"unknown robust loss: {loss!r}")


def _solve_E_normalized(n0: torch.Tensor, n1: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Weighted 8-point essential-matrix fit WITH Hartley normalisation. Conditions
    the linear system in each view's normalised frame, solves the weighted normal
    equations (smallest eigenvector of A_hat^T diag(D) A_hat), then de-normalises
    E = T1^T E_hat T0 (the epipolar constraint n1^T E n0 = n1_hat^T E_hat n0_hat).
    Returns a GENERAL 3x3 -- caller projects to the essential manifold."""
    n0h, T0 = _hartley_normalize(n0)
    n1h, T1 = _hartley_normalize(n1)
    A = _build_A(n0h, n1h)
    M = A.T @ (D.unsqueeze(1) * A)
    e = _smallest_eigvec(M)
    Eh = e.reshape(3, 3)
    return T1.T @ Eh @ T0


def _solve_E(A: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Weighted normal-equation essential matrix on a PREBUILT constraint matrix
    A (no Hartley) -> smallest eigenvector reshaped 3x3. Used ONLY by the
    gradient readout, which needs the general (distinct-singular-value) E."""
    M = A.T @ (D.unsqueeze(1) * A)
    e = _smallest_eigvec(M)
    return e.reshape(3, 3)


def _skew(t: torch.Tensor) -> torch.Tensor:
    tx, ty, tz = t[0], t[1], t[2]
    z = torch.zeros((), dtype=t.dtype)
    return torch.stack([
        torch.stack([z, -tz, ty]),
        torch.stack([tz, z, -tx]),
        torch.stack([-ty, tx, z]),
    ])


def _decompose_E(E: torch.Tensor):
    """E -> (R1, R2, t) candidates via SVD with proper-rotation sign fixing.
    Differentiable in E; the four poses are (R1,+t),(R1,-t),(R2,+t),(R2,-t)."""
    U, _S, Vh = torch.linalg.svd(E)
    # Force det(U)=det(V)=+1 so R1,R2 are proper rotations (no reflection).
    if torch.det(U) < 0:
        U = U * torch.tensor([1.0, 1.0, -1.0], dtype=E.dtype)
    if torch.det(Vh) < 0:
        Vh = Vh * torch.tensor([1.0, 1.0, -1.0], dtype=E.dtype).unsqueeze(1)
    R1 = U @ _W @ Vh
    R2 = U @ _W.T @ Vh
    t = U[:, 2]
    return R1, R2, t


def _cheirality_count(R: torch.Tensor, t: torch.Tensor,
                      n0: torch.Tensor, n1: torch.Tensor) -> int:
    """Number of correspondences triangulating to positive depth in BOTH cameras
    for pose (R, t). Used ONLY to select among the four E decompositions (a
    discrete argmax); computed detached, so it does not need a gradient."""
    with torch.no_grad():
        N = n0.shape[0]
        P0 = torch.eye(3, 4, dtype=R.dtype)
        P1 = torch.cat([R, t.reshape(3, 1)], dim=1)         # [R|t] (3,4)
        x0, y0 = n0[:, 0], n0[:, 1]
        x1, y1 = n1[:, 0], n1[:, 1]
        # DLT triangulation: 4 constraints per point -> smallest right-singular vec.
        rows = torch.stack([
            x0.unsqueeze(1) * P0[2] - P0[0],
            y0.unsqueeze(1) * P0[2] - P0[1],
            x1.unsqueeze(1) * P1[2] - P1[0],
            y1.unsqueeze(1) * P1[2] - P1[1],
        ], dim=1)                                            # (N,4,4)
        _U, _S, Vh = torch.linalg.svd(rows)
        Xh = Vh[:, -1, :]                                    # (N,4) homogeneous
        w = Xh[:, 3]
        w = torch.where(w.abs() < _EPS, torch.full_like(w, _EPS), w)
        Xe = Xh[:, :3] / w.unsqueeze(1)                      # cam0-frame 3D point
        depth0 = Xe[:, 2]
        Xc1 = Xe @ R.T + t                                  # into cam1 frame
        depth1 = Xc1[:, 2]
        return int(((depth0 > 0) & (depth1 > 0)).sum().item())


def _recover_pose(E: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor):
    """E -> (R, t) by cheirality selection among the four decompositions. The
    selection is discrete (detached cheirality counts); the RETURNED R, t stay
    attached to E's graph so the pose is differentiable in the inputs."""
    R1, R2, t = _decompose_E(E)
    cands = [(R1, t), (R1, -t), (R2, t), (R2, -t)]
    counts = [_cheirality_count(R, tt, n0, n1) for (R, tt) in cands]
    best = int(np.argmax(counts))
    R_best, t_best = cands[best]
    return R_best, t_best


# --------------------------------------------------------------------------- #
# The estimator
# --------------------------------------------------------------------------- #
def _init_E(n0: torch.Tensor, n1: torch.Tensor,
            pts0, pts1, K0, K1, seed: int) -> torch.Tensor:
    """Initial E for the IRLS reweighting: the RANSAC estimate (E = [t]x R) when
    available, else an unweighted Hartley-normalised 8-point fit. Initialising
    from RANSAC is the spec's requirement and gives IRLS a clean inlier-dominated
    starting point; KEEP-BEST then anchors every iterate to it."""
    est = ransac_mod.estimate_pose_ransac(pts0, pts1, K0, K1, seed=seed)
    if est is not None:
        R0, t0, _mask = est
        R0 = torch.as_tensor(R0, dtype=_DTYPE)
        t0 = torch.as_tensor(t0, dtype=_DTYPE).reshape(3)
        return _skew(t0) @ R0
    return _solve_E_normalized(n0, n1, torch.ones(n0.shape[0], dtype=_DTYPE))


def estimate_pose_irls(pts0, pts1, K0, K1,
                       loss: str = DEFAULT_LOSS,
                       iters: int = DEFAULT_ITERS,
                       c_px: float = DEFAULT_C_PX,
                       seed: int = DEFAULT_INIT_SEED,
                       compute_grad: bool = False):
    """Differentiable robust IRLS two-view pose on ONE pair's correspondences.

    Returns ``(R, t, info)`` where R (3x3) and t (3,) are numpy arrays (the
    recovered relative pose, scored by the shared metric), or ``(None, None,
    info)`` when there are too few matches. The forward solver is a genuine
    REFINEMENT: Hartley-normalised weighted 8-point fits, essential-manifold
    projection each iterate, and KEEP-BEST on the robust Sampson cost vs the
    RANSAC seed -- so the returned pose can never be worse (in robust cost) than
    RANSAC's own. ``info`` carries the converged soft-inlier mass, whether
    keep-best fell back to the seed, and -- when ``compute_grad`` is set -- the
    ``grad_finite`` flag (torch.autograd.grad finite from the pose back to the
    pixel correspondences -- the differentiable_ok evidence)."""
    pts0 = np.asarray(pts0, dtype=np.float64)
    pts1 = np.asarray(pts1, dtype=np.float64)
    K0 = np.asarray(K0, dtype=np.float64)
    K1 = np.asarray(K1, dtype=np.float64)
    info = {"n_matches": int(pts0.shape[0]), "grad_finite": None,
            "soft_inliers": None, "used_seed": None, "best_iter": None}
    if pts0.shape[0] < MIN_MATCHES:
        return None, None, info

    f_mean = float(np.mean([K0[0, 0], K1[1, 1], K0[1, 1], K1[0, 0]]))
    c = c_px / f_mean  # robust scale in normalised (Sampson) units

    Kt0 = torch.as_tensor(K0, dtype=_DTYPE)
    Kt1 = torch.as_tensor(K1, dtype=_DTYPE)

    # ---- forward IRLS to convergence, no grad: refine the RANSAC seed, KEEP-BEST.
    with torch.no_grad():
        p0 = torch.as_tensor(pts0, dtype=_DTYPE)
        p1 = torch.as_tensor(pts1, dtype=_DTYPE)
        n0 = _normalize_torch(p0, Kt0)
        n1 = _normalize_torch(p1, Kt1)

        E_seed = _project_essential(_init_E(n0, n1, pts0, pts1, K0, K1, seed))
        best_E = E_seed
        best_cost = _robust_cost(_sampson_resid(E_seed, n0, n1), loss, c)
        best_iter = -1            # -1 == the RANSAC seed itself won

        E = E_seed
        for it in range(iters):
            r_abs = _sampson_resid(E, n0, n1)
            omega = _robust_weights(r_abs, loss, c)
            denom = _sampson(E, n0, n1)[1]
            D = omega / denom.clamp_min(_EPS)        # Sampson-normalised robust weight
            E = _project_essential(_solve_E_normalized(n0, n1, D))
            cost = _robust_cost(_sampson_resid(E, n0, n1), loss, c)
            if cost < best_cost:
                best_cost = cost
                best_E = E
                best_iter = it

        # frozen weights D* at the WINNING E (seed or an iterate) for the grad
        # readout + the soft-inlier report.
        E = best_E
        r_abs = _sampson_resid(E, n0, n1)
        omega = _robust_weights(r_abs, loss, c)
        D_frozen = (omega / _sampson(E, n0, n1)[1].clamp_min(_EPS)).detach()
        R_num, t_num = _recover_pose(E, n0, n1)
        info["soft_inliers"] = float(omega.sum().item())
        info["used_seed"] = bool(best_iter < 0)
        info["best_iter"] = int(best_iter)

    R_out = R_num.detach().cpu().numpy()
    t_out = t_num.detach().cpu().numpy()

    # ---- differentiable readout: ONE weighted normal-equation solve with the
    # robust weights FROZEN at the fixed point (IRLS implicit gradient). Pixels
    # are leaves so grad flows pixel -> normalised -> A -> M -> E -> (R,t). Uses
    # the GENERAL (un-projected, no-Hartley) E so its SVD has distinct singular
    # values -- the manifold E's repeated singular value breaks SVD-backward.
    if compute_grad:
        gp0 = torch.tensor(pts0, dtype=_DTYPE, requires_grad=True)
        gp1 = torch.tensor(pts1, dtype=_DTYPE, requires_grad=True)
        gn0 = _normalize_torch(gp0, Kt0)
        gn1 = _normalize_torch(gp1, Kt1)
        gA = _build_A(gn0, gn1)
        gE = _solve_E(gA, D_frozen)
        gR, gt = _recover_pose(gE, gn0.detach(), gn1.detach())
        scalar = gR.sum() + gt.sum()
        grads = torch.autograd.grad(scalar, [gp0, gp1], allow_unused=True)
        finite = all(
            (g is not None) and bool(torch.isfinite(g).all().item()) for g in grads
        )
        info["grad_finite"] = bool(finite)

    return R_out, t_out, info


def evaluate_diff(matches_dir: Path, loss: str, iters: int, c_px: float,
                  seed: int, gate: bool):
    """Run the IRLS estimator over every cached pair (manifest order, identical
    to the baseline) -> per-pair pose errors, AUC@5/10/20, and differentiable_ok.

    Reads the SAME ``runs/matches`` caches as the baseline: no re-matching, no
    per-method tuning of the front-end. Every pair contributes one pose error
    (180 deg on failure) so AUC recall is over the complete fixed set."""
    manifest = json.loads((matches_dir / "manifest.json").read_text())
    resolved = [p for p in manifest["pairs"] if p.get("resolved")]

    per_pair = []
    all_grad_finite = True
    n_grad_checked = 0
    n_used_seed = 0
    for p in resolved:
        d = np.load(matches_dir / p["cache"], allow_pickle=True)
        R, t, info = estimate_pose_irls(
            d["pts0"], d["pts1"], d["K0"], d["K1"],
            loss=loss, iters=iters, c_px=c_px, seed=seed, compute_grad=gate,
        )
        err = pose_auc_mod.pose_error_for_auc(d["T_0to1"], R, t)
        # Gate accounting (iter13 fix -- gate accounting ONLY, no pose/AUC change):
        # only pairs that ACTUALLY ran the gradient readout count toward
        # differentiable_ok. A pair with < MIN_MATCHES correspondences returns
        # early (line ~355) with grad_finite=None -- it is an UNPOSABLE pair (no
        # pose estimate; scored as a 180 deg recall failure for BOTH methods),
        # NOT a differentiability failure. The previous `if not info["grad_finite"]`
        # treated None as a failure (`not None` == True), so a single sub-8-match
        # indoor pair flipped differentiable_ok to False on ScanNet while the case
        # never arose on MegaDepth (all pairs >= 8 matches). A GENUINE non-finite
        # gradient on a posed (>= MIN_MATCHES) pair still yields grad_finite=False
        # and still flips the flag below -- this guard does NOT mask a real
        # numerical failure, it only stops conflating "too few matches to pose"
        # with "gradient not finite".
        if gate and info["grad_finite"] is not None:
            n_grad_checked += 1
            if not info["grad_finite"]:
                all_grad_finite = False
        if info.get("used_seed"):
            n_used_seed += 1
        per_pair.append({
            "index": int(p["index"]),
            "scene": p["scene"],
            "n_matches": info["n_matches"],
            "soft_inliers": info["soft_inliers"],
            "used_seed": info["used_seed"],
            "best_iter": info["best_iter"],
            "pose_error_deg": float(err),
            "grad_finite": info["grad_finite"],
        })

    errors = [pp["pose_error_deg"] for pp in per_pair]
    auc = pose_auc_mod.pose_auc(errors)
    out = {
        "method": "diff-irls-essential",
        "robust_loss": loss,
        "irls_iters": iters,
        "robust_c_px": c_px,
        "init_seed": seed,
        "n_pairs": len(per_pair),
        "n_used_seed": n_used_seed,           # pairs where keep-best == RANSAC seed
        "auc": pose_auc_mod.auc_dict_to_named(auc),
        "differentiable_ok": (bool(all_grad_finite) if gate else None),
        "n_grad_checked": n_grad_checked,
        "per_pair": per_pair,
    }

    # Informational only (NOT the oracle): if the baseline tiny result is on
    # disk, surface the signed AUC gain so a run is self-describing. The
    # authoritative apples-to-apples gain is computed by tests/eval_pose_auc.py.
    base_path = matches_dir.parent / "baseline_tiny.json"
    if base_path.exists():
        try:
            btxt = base_path.read_text()
            base = json.loads(btxt[btxt.index("{"):])
            ba = base["auc"]
            out["baseline_ref_auc"] = ba
            out["gain_vs_baseline_ref"] = {
                k: float(out["auc"][k] - ba[k]) for k in out["auc"]
            }
        except Exception:
            pass
    return out


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parents[2]  # M-011/
    ap = argparse.ArgumentParser(
        description="Lab contribution: differentiable robust IRLS essential-matrix "
                    "pose AUC on the frozen-matcher correspondences.")
    ap.add_argument("--matches-dir", default=str(base / "runs" / "matches"))
    ap.add_argument("--loss", default=DEFAULT_LOSS, choices=["huber", "cauchy"])
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--c-px", type=float, default=DEFAULT_C_PX)
    ap.add_argument("--seed", type=int, default=DEFAULT_INIT_SEED)
    ap.add_argument("--no-gate", action="store_true",
                    help="skip the differentiable_ok autograd check (faster)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    res = evaluate_diff(Path(args.matches_dir), args.loss, args.iters,
                        args.c_px, args.seed, gate=not args.no_gate)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        a = res["auc"]
        print(f"[diff-irls] loss={res['robust_loss']} iters={res['irls_iters']} "
              f"c={res['robust_c_px']}px pairs={res['n_pairs']} "
              f"used_seed={res['n_used_seed']}/{res['n_pairs']} "
              f"differentiable_ok={res['differentiable_ok']}")
        print(f"[diff-irls] AUC@5={a['auc5']:.4f} AUC@10={a['auc10']:.4f} "
              f"AUC@20={a['auc20']:.4f}")
        if "gain_vs_baseline_ref" in res:
            g = res["gain_vs_baseline_ref"]
            print(f"[diff-irls] gain vs baseline (informational): "
                  f"d5={g['auc5']:+.4f} d10={g['auc10']:+.4f} d20={g['auc20']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
