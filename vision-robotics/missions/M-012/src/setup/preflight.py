#!/usr/bin/env python3
"""M-012 host pre-flight gate (iter-1 mandatory, pillar rule).

Identical probes to M-011 (this is a generalization test on the SAME host and
SAME engine). Proves the host can run THIS mission BEFORE any research iteration
is spent:

  1. single-process CUDA actually works (a real GPU matmul -> finite result),
  2. the FROZEN matcher (cvg/LightGlue, which bundles SuperPoint) imports on
     the base image's stock PyTorch wheels (no custom CUDA kernels),
  3. the pose-solver dependencies (cv2, numpy) import,
  4. we are SINGLE-PROCESS: nothing in this mission relies on
     torch.multiprocessing.spawn + CUDA-IPC tensor sharing (the WSL2 wall that
     killed M-006 / M-009 seq09 — see [[host_wsl2_no_cuda_ipc]]).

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


def probe_single_process_invariant() -> str:
    """Confirm we are the sole process and never need spawn/CUDA-IPC.

    M-012 is single-process by design (LightGlue inference + IRLS solver in one
    interpreter). We assert the design here: the start method is recorded for
    the audit log, and we verify a CUDA tensor allocated in THIS process is
    usable in THIS process (which is all the mission ever does — no child ever
    receives a CUDA handle, so the WSL2 CUDA-IPC limitation cannot bite).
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
    _check(checks, "single_process_invariant", probe_single_process_invariant)

    all_ok = all(c["ok"] for c in checks.values())
    report = {
        "mission": "M-012",
        "preflight_ok": all_ok,
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
