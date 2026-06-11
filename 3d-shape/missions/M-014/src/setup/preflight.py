#!/usr/bin/env python3
"""M-014 host pre-flight smoke test (code_plan Step 1).

Fail-FAST on host incompatibility BEFORE spending any research iteration on the
science. Per the env-is-baseline rule and the M-006 post-mortem, the cheapest
probe for each declared host requirement runs here; any failure should route the
mission straight to `failed` with a `preflight-failed` attempt rather than into
the plan/execute loop.

What this mission actually needs from the host (deliberately MINIMAL — this is
why a single-process frozen-backbone + thin-optimizer algorithm was chosen after
M-006 died on WSL2 CUDA-IPC):

  1. A CUDA-visible GPU (frozen DA-v2 inference + the TTO inner loop run on it).
  2. A finite CUDA matmul (driver/runtime actually works, not just enumerable).
  3. SINGLE-PROCESS only — we explicitly do NOT probe multiprocess/CUDA-IPC,
     because this mission never spawns CUDA-sharing children. If a future step
     ever reaches for torch.multiprocessing with shared CUDA tensors, that is a
     host-incompatible design on this WSL2 box ([[host_wsl2_no_cuda_ipc]]) and
     must be rejected at design time, not worked around here.

Deterministic: same host -> same verdict. Prints a one-line JSON summary and
exits 0 on success, non-zero on any failed probe (so a wrapper can branch on the
exit code). The mission-step turn that runs this interprets a non-zero exit as a
preflight failure.

Run (inside the container):
  docker compose run --rm 3d-shape python src/setup/preflight.py
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    report: dict[str, object] = {
        "probe": "M-014-preflight",
        "ok": False,
        "checks": {},
    }
    checks: dict[str, object] = report["checks"]  # type: ignore[assignment]

    # ── Probe 1: torch imports and reports a CUDA build ──────────────────
    try:
        import torch
    except Exception as exc:  # pragma: no cover - import failure is terminal
        checks["torch_import"] = f"FAIL: {exc!r}"
        print(json.dumps(report))
        return 1
    checks["torch_import"] = "ok"
    checks["torch_version"] = torch.__version__
    checks["cuda_build_version"] = torch.version.cuda

    # ── Probe 2: a CUDA device is actually visible ───────────────────────
    if not torch.cuda.is_available():
        checks["cuda_available"] = "FAIL: torch.cuda.is_available() is False"
        print(json.dumps(report))
        return 2
    checks["cuda_available"] = "ok"
    try:
        checks["device_name"] = torch.cuda.get_device_name(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        checks["compute_capability"] = f"{cc_major}.{cc_minor}"
    except Exception as exc:
        checks["device_query"] = f"FAIL: {exc!r}"
        print(json.dumps(report))
        return 2

    # ── Probe 3: a finite CUDA matmul (driver/runtime really works) ──────
    # Seeded so the value is deterministic across runs on the same host.
    try:
        gen = torch.Generator(device="cuda").manual_seed(0)
        a = torch.randn(256, 256, device="cuda", generator=gen)
        b = torch.randn(256, 256, device="cuda", generator=gen)
        c = (a @ b).sum().item()
        if not (c == c) or c in (float("inf"), float("-inf")):  # NaN/inf guard
            checks["cuda_matmul"] = f"FAIL: non-finite result {c}"
            print(json.dumps(report))
            return 3
        checks["cuda_matmul"] = "ok"
    except Exception as exc:
        checks["cuda_matmul"] = f"FAIL: {exc!r}"
        print(json.dumps(report))
        return 3

    # ── Probe 4 (assertion, not a spawn): single-process only ────────────
    # We do NOT launch a second CUDA process. This records the design contract
    # so the post-mortem can show the host was used within its known limits.
    checks["concurrency_model"] = "single-process (no multiprocess / CUDA-IPC)"

    report["ok"] = True
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
