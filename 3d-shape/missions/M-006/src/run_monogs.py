#!/usr/bin/env python
"""M-006 Step 2 — run MonoGS monocular SLAM on Replica office_0.

This is a *thin wrapper* around MonoGS's own, unmodified ``slam.py`` entry point.
Per the mission charter this is a VIZ-FIRST mission: we do NOT touch MonoGS core
algorithm code. We only (a) build a runtime config that points MonoGS at our
staged dataset and runs headless, (b) invoke the official CLI, and (c) normalize
the artifacts MonoGS produces into the stable paths the rest of the pipeline
(Step 3 eval, Step 4 viewer) expects:

    runs/MEASURED-001/office_0.ply     final Gaussian map (numeric + visual oracle)
    runs/MEASURED-001/poses_est.npy    estimated camera trajectory (N,4,4), best-effort
    runs/MEASURED-001/tracking.log     full MonoGS stdout/stderr (tracking-lost check)
    runs/MEASURED-001/run_summary.json provenance for the build_artifact step

Design choice — subprocess + artifact discovery, NOT internal-API import:
MonoGS's public surface is the ``python slam.py --config <yaml> --eval`` CLI,
which is stable across the pinned commit. Its in-memory attribute names
(frontend.gaussians, keyframe pose tensors, ...) are NOT a public contract and
drift between commits, so we drive the documented CLI and then *discover* the
files it wrote. The exact save-dir layout is the one assumption that must be
confirmed against a real run — see CLAUDE.md Trap #7.

CLAUDE.md Trap #3 (16 GB VRAM is tight at 1200x680): if MonoGS OOMs during
mapping, re-run with ``--downscale 2`` to drop to ~600x340; PSNR ceiling falls
~2 dB but stays well above the 33 dB floor.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

MONOGS_DIR = os.environ.get("MONOGS_DIR", "/opt/MonoGS")


# --------------------------------------------------------------------------- #
# Config loading (inherit_from aware)                                         #
# --------------------------------------------------------------------------- #
def _load_monogs_config(config_path: str) -> dict:
    """Fully resolve a MonoGS config, honoring its custom ``inherit_from`` key.

    Prefer MonoGS's own loader (so we match its merge semantics exactly); fall
    back to a self-contained recursive merge if the helper moved/renamed across
    commits. ``inherit_from`` paths are resolved relative to the MonoGS repo root
    (that is how slam.py resolves them when run with cwd=MONOGS_DIR).
    """
    try:
        sys.path.insert(0, MONOGS_DIR)
        from utils.config_utils import load_config  # type: ignore

        return load_config(config_path)
    except Exception as exc:  # pragma: no cover - fallback path
        print(f"[run_monogs] MonoGS load_config unavailable ({exc!r}); "
              f"using built-in inherit_from resolver", flush=True)

    def _merge(base: dict, override: dict) -> dict:
        out = dict(base)
        for k, v in override.items():
            if k in out and isinstance(out[k], dict) and isinstance(v, dict):
                out[k] = _merge(out[k], v)
            else:
                out[k] = v
        return out

    def _load(path: str) -> dict:
        with open(path, "r") as fh:
            cfg = yaml.safe_load(fh) or {}
        parent_rel = cfg.pop("inherit_from", None)
        if parent_rel:
            parent_path = os.path.join(MONOGS_DIR, parent_rel)
            cfg = _merge(_load(parent_path), cfg)
        return cfg

    return _load(config_path)


# --------------------------------------------------------------------------- #
# Pose conversion helpers                                                     #
# --------------------------------------------------------------------------- #
def _quat_to_mat(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    """TUM line (t, quaternion) -> 4x4 homogeneous camera-to-world matrix."""
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 0.0 if n < 1e-12 else 2.0 / n
    xx, yy, zz = qx * qx * s, qy * qy * s, qz * qz * s
    xy, xz, yz = qx * qy * s, qx * qz * s, qy * qz * s
    wx, wy, wz = qw * qx * s, qw * qy * s, qw * qz * s
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1], m[0, 2] = 1 - (yy + zz), xy - wz, xz + wy
    m[1, 0], m[1, 1], m[1, 2] = xy + wz, 1 - (xx + zz), yz - wx
    m[2, 0], m[2, 1], m[2, 2] = xz - wy, yz + wx, 1 - (xx + yy)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def _discover_and_convert_poses(save_dir: str) -> np.ndarray | None:
    """Best-effort recovery of the estimated trajectory MonoGS dumped.

    MonoGS's eval path writes a trajectory (TUM ``.txt`` or a ``.npy`` of 4x4
    matrices) under the save dir. We glob for the likeliest candidates rather
    than hard-coding a path that may drift between commits. Returns (N,4,4) or
    None if nothing parseable was found (the primary metric renders at GT poses,
    so a missing estimate degrades only the ATE secondary + viewer Replay).
    """
    npy_cands = sorted(
        glob.glob(os.path.join(save_dir, "**", "*est*.npy"), recursive=True)
        + glob.glob(os.path.join(save_dir, "**", "*traj*.npy"), recursive=True)
    )
    for path in npy_cands:
        try:
            arr = np.load(path)
            if arr.ndim == 3 and arr.shape[1:] == (4, 4):
                print(f"[run_monogs] poses_est from {path} ({arr.shape[0]} poses)")
                return arr.astype(np.float64)
        except Exception:
            continue

    txt_cands = sorted(
        glob.glob(os.path.join(save_dir, "**", "*est*.txt"), recursive=True)
        + glob.glob(os.path.join(save_dir, "**", "*traj*.txt"), recursive=True)
    )
    for path in txt_cands:
        mats = []
        try:
            with open(path, "r") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) == 8:  # TUM: ts tx ty tz qx qy qz qw
                        mats.append(_quat_to_mat(*[float(p) for p in parts[1:]]))
                    elif len(parts) == 16:  # flattened 4x4
                        mats.append(np.array(parts, dtype=np.float64).reshape(4, 4))
        except Exception:
            continue
        if mats:
            print(f"[run_monogs] poses_est from {path} ({len(mats)} poses)")
            return np.stack(mats, axis=0)

    print("[run_monogs] WARN: no estimated trajectory found under save_dir; "
          "poses_est.npy will be omitted (Replay falls back to GT traj).")
    return None


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Run MonoGS mono SLAM on Replica.")
    ap.add_argument("--scene", default="office0")
    ap.add_argument("--out", default="runs/MEASURED-001",
                    help="output dir (relative to /workspace)")
    ap.add_argument("--config", default=None,
                    help="MonoGS config yaml; defaults to the scene's mono config")
    ap.add_argument("--dataset", default=None,
                    help="staged dataset dir; defaults to runs/data/<scene>")
    ap.add_argument("--downscale", type=int, default=1,
                    help="Trap #3 OOM escape hatch: integer image downscale factor")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    save_dir = os.path.join(out, "_monogs_out")
    os.makedirs(save_dir, exist_ok=True)

    dataset = os.path.abspath(args.dataset or os.path.join("runs/data", args.scene))
    if not os.path.isdir(dataset):
        print(f"[run_monogs] FATAL: dataset not found at {dataset}", flush=True)
        return 2

    config_path = args.config or os.path.join(
        MONOGS_DIR, "configs", "mono", "replica", f"{args.scene}.yaml")
    if not os.path.isfile(config_path):
        print(f"[run_monogs] FATAL: config not found at {config_path}", flush=True)
        return 2

    cfg = _load_monogs_config(config_path)

    # --- runtime overrides ---------------------------------------------------
    cfg.setdefault("Dataset", {})["dataset_path"] = dataset
    res = cfg.setdefault("Results", {})
    res["save_results"] = True
    res["save_dir"] = save_dir
    res["use_gui"] = False          # headless container, no X server
    res["eval_rendering"] = True    # MonoGS dumps its own traj/metrics we then discover
    if args.downscale > 1:
        # Trap #3: shrink the loaded frames. MonoGS reads Dataset.{H,W} when set;
        # we scale whatever the base config declared.
        ds = cfg["Dataset"]
        if "H" in ds and "W" in ds:
            ds["H"] = int(ds["H"]) // args.downscale
            ds["W"] = int(ds["W"]) // args.downscale

    # Flat config (no inherit_from) so slam.py loads it verbatim.
    run_cfg_path = os.path.join(out, "_run_config.yaml")
    with open(run_cfg_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"[run_monogs] wrote runtime config -> {run_cfg_path}")
    print(f"[run_monogs] dataset={dataset}")
    print(f"[run_monogs] save_dir={save_dir}")

    # --- invoke the official MonoGS CLI -------------------------------------
    env = dict(os.environ)
    env["PYTHONPATH"] = MONOGS_DIR + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "slam.py", "--config", run_cfg_path, "--eval"]
    log_path = os.path.join(out, "tracking.log")
    print(f"[run_monogs] exec: {' '.join(cmd)} (cwd={MONOGS_DIR})")
    started = datetime.now(timezone.utc)
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, cwd=MONOGS_DIR, env=env,
                              stdout=logf, stderr=subprocess.STDOUT)
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    print(f"[run_monogs] slam.py exit={proc.returncode} elapsed={elapsed:.0f}s "
          f"(log: {log_path})")

    if proc.returncode != 0:
        _tail(log_path)
        print("[run_monogs] FATAL: MonoGS run failed (see tracking.log tail above)")
        return proc.returncode

    # Guard: a non-zero exit isn't the only failure mode — a tracking-lost event
    # is a hard_constraint violation even if the process exits 0.
    if _log_has_tracking_failure(log_path):
        print("[run_monogs] FATAL: tracking-lost / NaN-pose marker in log "
              "(hard_constraint violation)")
        return 3

    # --- normalize artifacts -------------------------------------------------
    ply_src = _discover_ply(save_dir)
    if ply_src is None:
        _tail(log_path)
        print("[run_monogs] FATAL: no point_cloud.ply produced under save_dir")
        return 4
    ply_dst = os.path.join(out, "office_0.ply")
    _copyfile(ply_src, ply_dst)
    ply_mb = os.path.getsize(ply_dst) / (1024 * 1024)
    print(f"[run_monogs] ply: {ply_src} -> {ply_dst} ({ply_mb:.2f} MB)")

    poses = _discover_and_convert_poses(save_dir)
    poses_path = None
    if poses is not None:
        poses_path = os.path.join(out, "poses_est.npy")
        np.save(poses_path, poses)
        print(f"[run_monogs] poses_est -> {poses_path} {poses.shape}")

    summary = {
        "mission": "M-006",
        "scene": args.scene,
        "monogs_commit": os.environ.get("MONOGS_COMMIT", "see-Dockerfile-ARG"),
        "config_used": run_cfg_path,
        "dataset": dataset,
        "downscale": args.downscale,
        "slam_returncode": proc.returncode,
        "mapping_wallclock_seconds": round(elapsed, 1),
        "ply_path": ply_dst,
        "ply_filesize_mb": round(ply_mb, 3),
        "poses_est_path": poses_path,
        "tracking_log": log_path,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = os.path.join(out, "run_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[run_monogs] summary -> {summary_path}")
    print("[run_monogs] OK")
    return 0


def _discover_ply(save_dir: str) -> str | None:
    """Pick the final Gaussian map. Prefer a 'final' dir, else highest iteration."""
    cands = glob.glob(os.path.join(save_dir, "**", "point_cloud.ply"), recursive=True)
    if not cands:
        cands = glob.glob(os.path.join(save_dir, "**", "*.ply"), recursive=True)
    if not cands:
        return None
    final = [c for c in cands if "final" in c.lower()]
    if final:
        return max(final, key=os.path.getsize)

    def _iter_key(path: str) -> int:
        # .../iteration_30000/point_cloud.ply -> 30000
        for token in path.replace("\\", "/").split("/"):
            if token.startswith("iteration_"):
                try:
                    return int(token.split("_", 1)[1])
                except ValueError:
                    pass
        return -1

    return max(cands, key=lambda c: (_iter_key(c), os.path.getsize(c)))


def _log_has_tracking_failure(log_path: str) -> bool:
    markers = ("tracking lost", "tracking-lost", "nan pose", "nan in pose",
               "diverged", "tracking failed")
    try:
        with open(log_path, "r", errors="ignore") as fh:
            text = fh.read().lower()
    except OSError:
        return False
    return any(m in text for m in markers)


def _tail(path: str, n: int = 30) -> None:
    try:
        with open(path, "r", errors="ignore") as fh:
            lines = fh.readlines()
        print(f"--- tail({n}) {path} ---")
        for line in lines[-n:]:
            print(line.rstrip())
        print("--- end tail ---")
    except OSError:
        pass


def _copyfile(src: str, dst: str) -> None:
    import shutil
    shutil.copyfile(src, dst)


if __name__ == "__main__":
    raise SystemExit(main())
