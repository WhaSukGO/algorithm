#!/usr/bin/env python3
"""probe_no_cuda_ipc.py — STATIC single-process / no-CUDA-IPC audit for DPV-SLAM++.

This is the M-007 gating invariant (../../CLAUDE.md hard rule, spec hard_constraint
#1): DPV-SLAM++ MUST NOT share live CUDA tensors across spawned processes. M-006
(MonoGS) died on exactly that — the WSL2 CUDA-IPC `invalid resource handle` wall.

It is a *static* audit (read-only grep over the pinned upstream source), NOT a
runtime probe — deterministic by construction (same pinned SHA -> same verdict),
which is what v3-C ("oracle obsession") demands. It runs at BUILD time from the
Dockerfile so the image cannot go GREEN if the invariant is violated, and it doubles
as a regression tripwire: if a different commit ever introduces a NEW multiprocessing
call site, or drops the .cpu() fence in the loop-closure PGO hand-off, the build fails.

Verdict JSON is printed to stdout; exit code is non-zero iff the invariant is broken.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Files at the pinned SHA (859bbbf) that use a multiprocessing primitive, each
# audited to pass ONLY cpu/numpy data across the process boundary. The probe FAILS
# if it finds an mp primitive in any file NOT on this allowlist (an unaudited call
# site = a regression that must be re-reviewed before it can be trusted).
AUDITED = {
    "demo.py":
        "image-reader Process: passes CPU numpy frames through a Queue (no CUDA).",
    "dpvo/stream.py":
        "image/video stream readers: CPU numpy frames over a Queue (no CUDA).",
    "evaluate_kitti.py":
        "kitti_image_stream Process: CPU numpy frames over a Queue; CUDA upload "
        "happens in the MAIN process after queue.get().",
    "dpvo/dpvo.py":
        "only sets mp.set_start_method('spawn') so child readers spawn cleanly; "
        "the SLAM/CUDA compute itself runs in this main process.",
    "dpvo/loop_closure/long_term.py":
        "loop-closure PGO via mp.Pool: every tensor is .cpu()'d BEFORE crossing "
        "(pred_poses=...Inv().cpu(), sim3 prep .cpu()); results return via a "
        "Manager().Queue() and are .cuda()'d only AFTER retrieval in the main proc.",
    "dpvo/loop_closure/retrieval/retrieval_dbow.py":
        "DBoW retrieval Process: CPU images/descriptors over Queues; DBoW2 is CPU.",
    "dpvo/loop_closure/retrieval/image_cache.py":
        "multiprocessing.Pool for CPU image (de)serialisation; no CUDA tensors.",
    # Sibling eval scripts for datasets M-007 does NOT run (we run KITTI via the
    # audited evaluate_kitti.py). Verified read-only at SHA 859bbbf to be
    # STRUCTURALLY IDENTICAL to evaluate_kitti.py: a Process(target=*_image_stream)
    # reader that .cpu().numpy()s frames over a Queue, with .cuda() only in the
    # MAIN process after queue.get(). No live CUDA tensor crosses the boundary.
    "evaluate_euroc.py":
        "euroc_image_stream Process: CPU numpy frames over a Queue; CUDA upload "
        "happens in the MAIN process after queue.get() (structurally == kitti).",
    "evaluate_icl_nuim.py":
        "icl_nuim image_stream Process: CPU numpy frames over a Queue; CUDA upload "
        "happens in the MAIN process after queue.get() (structurally == kitti).",
    "evaluate_tum.py":
        "tum image_stream Process: CPU numpy frames over a Queue; CUDA upload "
        "happens in the MAIN process after queue.get() (structurally == kitti).",
}

# Any token that, appearing in a source file, means it touches the multiprocessing
# machinery and therefore must be on the AUDITED allowlist.
MP_TOKENS = re.compile(
    r"\b(?:torch\.multiprocessing|from\s+multiprocessing|import\s+multiprocessing"
    r"|mp\.Process|mp\.Pool|mp\.spawn|set_start_method|\.share_memory_\(|Process\(|Pool\()\b"
)

# The .cpu() fence in the loop-closure PGO hand-off that makes the Pool safe.
# If upstream ever drops these, a live CUDA tensor could cross the Pool boundary.
CPU_FENCE_REQUIRED = (
    "dpvo/loop_closure/long_term.py",
    [r"\.Inv\(\)\.cpu\(\)", r"SE3_to_Sim3\(Gij\)\.data\[0\]\.cpu\(\)"],
)


def iter_py_files(root: Path):
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        # Skip vendored build tooling (pybind11) and DPVO's own test helpers; the
        # runtime SLAM path never imports them. `build/` is the setuptools artifact
        # tree (COPIES of already-audited dpvo/*.py — never imported at runtime);
        # `Pangolin/` is GUI/build tooling for the DPViewer we deliberately skip
        # (no X display — we render overlay.html offline). Both over-collected in the
        # iter-12 false positive (Trap #9); the audited source under dpvo/ still runs.
        if "/pybind11/" in f"/{rel}" or rel.startswith(
            ("DPViewer/", "DPRetrieval/", "build/", "Pangolin/")
        ):
            continue
        yield rel, p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpvo-dir", default="/opt/DPVO", type=Path)
    ap.add_argument("--json", action="store_true", help="(default on) emit verdict JSON")
    args = ap.parse_args()

    root: Path = args.dpvo_dir
    if not root.exists():
        print(json.dumps({"error": f"DPVO dir not found: {root}"}))
        return 2

    found: dict[str, list[str]] = {}
    for rel, path in iter_py_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hits = sorted({m.group(0) for m in MP_TOKENS.finditer(text)})
        if hits:
            found[rel] = hits

    unaudited = sorted(f for f in found if f not in AUDITED)

    # Re-affirm the loop-closure CPU fence at the pinned SHA.
    fence_file, fence_pats = CPU_FENCE_REQUIRED
    fence_path = root / fence_file
    cpu_fence_ok = False
    missing_fences: list[str] = []
    if fence_path.exists():
        ftext = fence_path.read_text(encoding="utf-8", errors="replace")
        for pat in fence_pats:
            if not re.search(pat, ftext):
                missing_fences.append(pat)
        cpu_fence_ok = not missing_fences
    else:
        missing_fences = ["<long_term.py not found>"]

    safe = (not unaudited) and cpu_fence_ok

    verdict = {
        "single_process_cuda_safe": safe,
        "dpvo_dir": str(root),
        "mp_call_sites_found": found,
        "unaudited_call_sites": unaudited,
        "cpu_fence_ok": cpu_fence_ok,
        "missing_cpu_fences": missing_fences,
        "audited_rationale": AUDITED,
    }
    print(json.dumps(verdict, indent=2))

    if not safe:
        sys.stderr.write(
            "\n[probe_no_cuda_ipc] FAIL — single-process / no-CUDA-IPC invariant broken.\n"
        )
        if unaudited:
            sys.stderr.write(f"  Unaudited multiprocessing call sites: {unaudited}\n")
        if missing_fences:
            sys.stderr.write(f"  Missing loop-closure .cpu() fences: {missing_fences}\n")
        sys.stderr.write(
            "  Per ../../CLAUDE.md: STOP — do NOT try to fix. Re-review upstream or pick "
            "a different SLAM, and record a single-process-violation in the postmortem.\n"
        )
        return 1

    print("\n[probe_no_cuda_ipc] PASS — all mp call sites audited; CUDA stays in-process.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
