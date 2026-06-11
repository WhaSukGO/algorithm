"""Assemble the final MEASURED-001.json from per-stage outputs.

This is the artifact the dashboard renders next to the simulated one.  Schema
mirrors the existing simulated artifact + adds `measured: true` and an
`extras.reproducibility` block with hardware / hashes / commit SHA.

Run inside container (so the SHA / git work the same as the rest):
    python algorithm/pose-tracking/src/measured/build_artifact.py \
        --run-dir runs/MEASURED-001 \
        --out runs/centerpoint-ab3dmot-nusc-mini-MEASURED-001.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def detect_hardware() -> dict:
    info: dict[str, str | None] = {}
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        info["nvidia_smi"] = None
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        info["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    except Exception:
        info["torch_version"] = None
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble MEASURED-001 artifact JSON.")
    p.add_argument("--run-dir", type=Path, required=True,
                   help="Dir containing detections.pkl, tracks.json, bev-frames.json, metrics.json")
    p.add_argument("--out", type=Path, required=True, help="Output artifact JSON")
    p.add_argument("--run-id", default="centerpoint-ab3dmot-nusc-mini-MEASURED-001")
    p.add_argument("--upstream-simulated",
                   default="centerpoint-ab3dmot-nusc-mini-001",
                   help="Simulated artifact runId being replaced; for lineage")
    args = p.parse_args(argv)

    metrics_path = args.run_dir / "metrics.json"
    tracks_path = args.run_dir / "tracks.json"
    bev_path = args.run_dir / "bev-frames.json"

    if not metrics_path.exists():
        print(f"ERROR: {metrics_path} missing — did `make eval` run?", file=sys.stderr)
        return 1

    metrics = json.loads(metrics_path.read_text())

    weights_path = os.environ.get("CENTERPOINT_WEIGHTS")
    weights_sha = sha256_of(Path(weights_path)) if weights_path and Path(weights_path).exists() else None

    artifact = {
        "runId": args.run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "measured": True,
        "simulated": False,
        "commit_status": "measured",
        "milestone": "M1-MEASURED",
        "metrics": {
            "AMOTA": metrics["AMOTA"],
            "AMOTP": metrics["AMOTP"],
            "IDS": metrics["IDS"],
            "FRAG": metrics.get("FRAG", 0),
            "MOTA": metrics.get("MOTA", 0.0),
            "MOTP": metrics.get("MOTP", 0.0),
            "RECALL": metrics.get("RECALL", 0.0),
        },
        "bev": {
            "kind": "bev-tracks",
            "framesUrl": f"/api/runs/{args.run_id}/bev-frames.json",
        },
        "notes": (
            "MEASURED on real nuScenes v1.0-mini val (mini_val split: scene-0103 + scene-0916). "
            "CenterPoint pretrained ckpt (centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus) "
            "+ AB3DMOT (Weng IROS 2020) with default per-class center-distance gates. "
            "All metrics are direct outputs of nuscenes-devkit TrackingEval (config: tracking_nips_2019). "
            "Compare to simulated counterpart `centerpoint-ab3dmot-nusc-mini-001` for delta analysis."
        ),
        "extras": {
            "dataset": "nuScenes v1.0-mini val (mini_val: scene-0103 + scene-0916)",
            "detector": {
                "type": "CenterPoint",
                "config": "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus",
                "score_thresh": 0.10,
            },
            "tracker": {
                "type": "AB3DMOT",
                "association": "Hungarian over center-distance, per-class gates",
                "min_hits": 3,
                "max_age": 2,
            },
            "per_class_metrics": metrics.get("per_class", {}),
            "upstream_simulated_artifact": args.upstream_simulated,
            "reproducibility": {
                "git_commit": git_commit(),
                "hardware": detect_hardware(),
                "weights_path": weights_path,
                "weights_sha256": weights_sha,
                "reproduce_command": "cd algorithm/pose-tracking && make all",
            },
            "paper_refs": [
                "Yin, Zhou, Krahenbuhl. Center-based 3D Object Detection and Tracking. CVPR 2021.",
                "Weng, Wang, Held, Kitani. AB3DMOT: A Baseline for 3D Multi-Object Tracking. IROS 2020.",
                "Caesar et al. nuScenes. CVPR 2020.",
            ],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"[done] wrote {args.out}")
    print(f"       AMOTA={artifact['metrics']['AMOTA']:.4f}  AMOTP={artifact['metrics']['AMOTP']:.4f}  IDS={artifact['metrics']['IDS']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
