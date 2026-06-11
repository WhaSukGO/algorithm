#!/usr/bin/env python3
"""M-013 host pre-flight gate (iter-1 mandatory, pillar rule).

Proves the host can run THIS mission BEFORE any research iteration is spent.
M-013 is M-011 with exactly ONE science change — the baseline solver family
switches from cv2.RANSAC to MAGSAC++ (cv2.USAC_MAGSAC) — so this preflight is
M-011's preflight PLUS one new probe that the strong-baseline primitive exists
and produces a finite (R, t) on a synthetic two-view fit.

Checks:
  1. single-process CUDA actually works (a real GPU matmul -> finite result),
  2. the FROZEN matcher (cvg/LightGlue, which bundles SuperPoint) imports on
     the base image's stock PyTorch wheels (no custom CUDA kernels),
  3. the pose-solver dependencies (cv2, numpy) import,
  4. we are SINGLE-PROCESS: nothing in this mission relies on
     torch.multiprocessing.spawn + CUDA-IPC tensor sharing (the WSL2 wall that
     killed M-006 / M-009 seq09 — see [[host_wsl2_no_cuda_ipc]]),
  5. NEW (M-013): MAGSAC++ is available — cv2.USAC_MAGSAC exists AND a 1-pair
     synthetic fit through findEssentialMat(method=USAC_MAGSAC)+recoverPose
     returns a finite (R, t). This is the only new host requirement vs M-011.

NOTE: the M-013 science path (MAGSAC baseline + diff-IRLS + pose_auc on reused
matches) is CPU-only. The GPU probes are kept for parity with M-011 (a fresh
container COULD re-run the frozen matcher), but the mission does not need GPU
because it reuses M-011's cached matches.

Emits one JSON object to stdout and exits non-zero on ANY failed check, so the
mission wrapper can fail-fast with a `preflight-failed` attempt instead of
entering the plan/execute loop on an incompatible host.
"""

from __future__ import annotations

import json
import sys
import traceback


def _check(checks: dict, name: str, fn) -> None:
    """Run one probe, recording {ok, detail} under `name`; never raises."""
    try:
        detail = fn()
        checks[name] = {"ok": True, "detail": detail}
    except Exception as exc:  # noqa: BLE001 — preflight must capture everything
        checks[name] = {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=3),
        }


def probe_torch_cuda() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    return f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}"


def probe_single_process_cuda_matmul() -> str:
    """The single-process CUDA smoke test: real GPU op, finite result."""
    import torch

    dev = torch.device("cuda:0")
    a = torch.randn(512, 512, device=dev)
    b = torch.randn(512, 512, device=dev)
    c = (a @ b).sum()
    torch.cuda.synchronize()
    val = c.item()
    if not (val == val and abs(val) != float("inf")):  # NaN/inf guard
        raise RuntimeError(f"GPU matmul produced non-finite value: {val}")
    return f"512x512 GPU matmul ok, sum={val:.3f}"


def probe_frozen_matcher_imports() -> str:
    """Import (do NOT instantiate — that downloads weights) the frozen matcher."""
    from lightglue import LightGlue, SuperPoint  # noqa: F401

    return "lightglue.{SuperPoint,LightGlue} import ok (stock wheels)"


def probe_pose_deps() -> str:
    import cv2
    import numpy  # noqa: F401

    # cv2.findEssentialMat / recoverPose are the external-baseline primitives.
    for fn in ("findEssentialMat", "recoverPose"):
        if not hasattr(cv2, fn):
            raise RuntimeError(f"cv2 missing {fn}")
    return f"opencv {cv2.__version__}, findEssentialMat+recoverPose present"


def probe_magsac_strong_baseline() -> str:
    """NEW (M-013): MAGSAC++ is available and returns a finite (R, t).

    The mission's ENTIRE science change is swapping the baseline solver to
    MAGSAC++ (cv2.USAC_MAGSAC). If this host's OpenCV lacks the USAC_MAGSAC
    flag, or it cannot solve a clean synthetic two-view fit, the comparison is
    impossible and we must fail fast here rather than mid-mission.

    We build a deterministic synthetic scene (fixed seed, known relative pose),
    project with an identity (normalized) camera, fit the essential matrix with
    method=cv2.USAC_MAGSAC, recover (R, t), and assert every entry is finite.
    """
    import cv2
    import numpy as np

    if not hasattr(cv2, "USAC_MAGSAC"):
        raise RuntimeError("cv2.USAC_MAGSAC missing — OpenCV lacks MAGSAC++")

    # Determinism: seed both numpy and OpenCV's RNG (USAC is randomized).
    rng = np.random.default_rng(0)
    cv2.setRNGSeed(0)

    # Known relative pose: small rotation about y + a baseline translation.
    theta = 0.12
    R_true = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float64,
    )
    t_true = np.array([0.6, -0.1, 0.2], dtype=np.float64)

    # Random 3D points in front of both cameras.
    n = 200
    X = np.empty((n, 3), dtype=np.float64)
    X[:, 0] = rng.uniform(-1.0, 1.0, n)
    X[:, 1] = rng.uniform(-1.0, 1.0, n)
    X[:, 2] = rng.uniform(4.0, 8.0, n)  # positive depth

    # Camera 1 at identity, camera 2 at (R_true, t_true). Identity intrinsics
    # => projected points are already in normalized image coordinates.
    x1 = X[:, :2] / X[:, 2:3]
    Xc2 = (R_true @ X.T).T + t_true
    x2 = Xc2[:, :2] / Xc2[:, 2:3]

    # Identity-camera essential-matrix fit with the STRONG robust estimator.
    K = np.eye(3, dtype=np.float64)
    E, mask = cv2.findEssentialMat(
        x1.astype(np.float64),
        x2.astype(np.float64),
        K,
        method=cv2.USAC_MAGSAC,
        prob=0.99999,
        threshold=0.5 / 1000.0,  # tight threshold in normalized units
    )
    if E is None or E.shape[0] < 3:
        raise RuntimeError(f"MAGSAC++ findEssentialMat returned E={E!r}")

    n_in, R_est, t_est, _ = cv2.recoverPose(E[:3, :3], x1, x2, K, mask=mask)
    if not (np.all(np.isfinite(R_est)) and np.all(np.isfinite(t_est))):
        raise RuntimeError(f"MAGSAC++ recoverPose non-finite: R={R_est}, t={t_est}")

    return (
        f"MAGSAC++ ok (cv2.USAC_MAGSAC); synthetic 200-pt fit -> "
        f"{int(n_in)} inliers, finite (R, t)"
    )


def probe_single_process_invariant() -> str:
    """Confirm we are the sole process and never need spawn/CUDA-IPC.

    M-013 (like M-011) is single-process by design (LightGlue inference + IRLS
    solver in one interpreter; the MAGSAC baseline is pure-CPU cv2). We assert
    the design here: the start method is recorded for the audit log, and we
    verify a CUDA tensor allocated in THIS process is usable in THIS process
    (no child ever receives a CUDA handle, so the WSL2 CUDA-IPC limitation
    cannot bite).
    """
    import torch
    import torch.multiprocessing as mp

    start_method = mp.get_start_method(allow_none=True)
    t = torch.ones(8, device="cuda:0")
    if t.sum().item() != 8.0:
        raise RuntimeError("in-process CUDA tensor unusable")
    return (
        f"single-process ok (mp start_method={start_method}); "
        "mission spawns no CUDA-sharing children"
    )


def main() -> int:
    checks: dict = {}
    _check(checks, "torch_cuda", probe_torch_cuda)
    _check(checks, "single_process_cuda_matmul", probe_single_process_cuda_matmul)
    _check(checks, "frozen_matcher_imports", probe_frozen_matcher_imports)
    _check(checks, "pose_deps", probe_pose_deps)
    _check(checks, "magsac_strong_baseline", probe_magsac_strong_baseline)
    _check(checks, "single_process_invariant", probe_single_process_invariant)

    all_ok = all(c["ok"] for c in checks.values())
    report = {
        "mission": "M-013",
        "preflight_ok": all_ok,
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
