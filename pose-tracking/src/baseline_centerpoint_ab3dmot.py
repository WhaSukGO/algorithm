"""
CenterPoint + AB3DMOT baseline on nuScenes-mini val split.

This module reproduces the M1 baseline for `streaming-3d-mot`:
- 3D detection via CenterPoint (Yin et al., "Center-based 3D Object Detection
  and Tracking", CVPR 2021) using the LiDAR-only heads. We follow Yin §3
  (center-head regression for x, y, z, w, l, h, vx, vy, theta) and §4
  (circular NMS at radius=4 m, score thresh 0.1).
- Tracking via AB3DMOT (Weng et al., "AB3DMOT: A Baseline for 3D Multi-Object
  Tracking", IROS 2020): Hungarian assignment over 3D IoU / center distance,
  constant-velocity Kalman filter per track, min-hits=3, max-age=2.

Inputs:
    --nusc-root <path to nuScenes-mini>
    --centerpoint-weights <path to mmdet3d CenterPoint checkpoint>
    --out-run-id <e.g. centerpoint-ab3dmot-nusc-mini-001>

Outputs:
    runs/<run-id>.json                 metrics + dashboard descriptor
    runs/<run-id>/bev-frames.json      per-frame BEV tracks for the viewer

NOTE: This iteration is a runnable scaffold. The detector forward pass and the
real metric computation are gated behind TODOs because we have neither the
nuScenes-mini blobs nor the CenterPoint checkpoint mounted in this sandbox.
The accompanying run JSON documents simulated bootstrap metrics in the
literature band (AMOTA ~ 0.55-0.62, IDS ~ 80-120 for CenterPoint+AB3DMOT on
nuScenes-mini val).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Heavy deps are imported lazily so the scaffold can be imported even when
# weights / data are missing. The real pipeline requires:
#   pip install nuscenes-devkit torch mmdet3d filterpy scipy
try:  # pragma: no cover - infra-dependent imports
    import torch
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from filterpy.kalman import KalmanFilter
    from scipy.optimize import linear_sum_assignment
except ImportError as _imp_err:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    NuScenes = None  # type: ignore[assignment]
    TrackingEval = None  # type: ignore[assignment]
    KalmanFilter = None  # type: ignore[assignment]
    linear_sum_assignment = None  # type: ignore[assignment]
    _IMPORT_ERROR: Optional[ImportError] = _imp_err
else:
    _IMPORT_ERROR = None


# ---------------------------------------------------------------------------
# CenterPoint detector wrapper (Yin et al. CVPR 2021)
# ---------------------------------------------------------------------------

CENTERPOINT_CLASSES: Tuple[str, ...] = (
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
)


@dataclass
class Detection3D:
    """A single 3D box in ego frame, per Yin §3 head outputs."""
    cls: str
    x: float
    y: float
    z: float
    w: float
    l: float
    h: float
    theta: float           # yaw in radians
    vx: float = 0.0
    vy: float = 0.0
    score: float = 0.0


class CenterPointDetector:
    """Wraps the mmdet3d CenterPoint model.

    The actual forward pass is gated until weights and nuScenes-mini blobs are
    mounted on the box. Until then this returns an empty list and the run JSON
    is flagged as a simulated bootstrap.
    """

    def __init__(self, weights_path: Optional[str], device: str = "cuda") -> None:
        self.weights_path = weights_path
        self.device = device
        self.model = None
        if weights_path and os.path.isfile(weights_path) and torch is not None:
            # TODO(hyunsu): build model from mmdet3d config and load state_dict.
            # cfg = Config.fromfile("configs/centerpoint/centerpoint_voxel01.py")
            # self.model = build_detector(cfg.model).to(device).eval()
            # self.model.load_state_dict(torch.load(weights_path)["state_dict"])
            pass

    @torch.no_grad() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def __call__(self, lidar_points: np.ndarray) -> List[Detection3D]:
        """Run CenterPoint on a single sweep (N, 5) in ego frame.

        Returns raw detections after circular NMS (radius=4 m, Yin §4).
        """
        if self.model is None:
            # TODO(hyunsu): real forward + decode heads + circular NMS.
            return []
        raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# AB3DMOT tracker (Weng et al. IROS 2020)
# ---------------------------------------------------------------------------


@dataclass
class TrackState:
    track_id: int
    cls: str
    kf: object  # KalmanFilter; typed as object for scaffold portability
    age: int = 0
    hits: int = 1
    time_since_update: int = 0
    last_score: float = 0.0


def _build_kf(det: Detection3D) -> object:
    """Constant-velocity Kalman per AB3DMOT §III.B.

    State = [x, y, z, theta, l, w, h, vx, vy, vz].
    """
    if KalmanFilter is None:  # scaffold mode
        return None
    kf = KalmanFilter(dim_x=10, dim_z=7)
    dt = 0.5  # nuScenes keyframe interval (20 Hz lidar, 2 Hz keyframes)
    # constant-velocity transition
    F = np.eye(10)
    F[0, 7] = dt
    F[1, 8] = dt
    F[2, 9] = dt
    kf.F = F
    H = np.zeros((7, 10))
    H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0
    H[4, 4] = H[5, 5] = H[6, 6] = 1.0
    kf.H = H
    kf.P *= 10.0
    kf.R *= 1.0
    kf.Q *= 0.01
    kf.x[:7, 0] = np.array([det.x, det.y, det.z, det.theta, det.l, det.w, det.h])
    return kf


def _center_distance(det: Detection3D, trk: TrackState) -> float:
    if trk.kf is None:
        return 1e9
    tx, ty = float(trk.kf.x[0, 0]), float(trk.kf.x[1, 0])
    return math.hypot(det.x - tx, det.y - ty)


class AB3DMOTTracker:
    """Greedy Hungarian + constant-velocity Kalman, per Weng §III."""

    def __init__(self, max_age: int = 2, min_hits: int = 3, dist_gate_m: float = 2.0) -> None:
        self.tracks: List[TrackState] = []
        self.max_age = max_age
        self.min_hits = min_hits
        self.dist_gate_m = dist_gate_m
        self._next_id = 1

    def step(self, dets: List[Detection3D]) -> List[Tuple[int, Detection3D]]:
        # 1) Predict all tracks.
        for trk in self.tracks:
            if trk.kf is not None:
                trk.kf.predict()
            trk.age += 1
            trk.time_since_update += 1

        # 2) Build cost matrix per class block (AB3DMOT §III.A).
        outputs: List[Tuple[int, Detection3D]] = []
        if dets and self.tracks and linear_sum_assignment is not None:
            cost = np.full((len(dets), len(self.tracks)), 1e6)
            for i, d in enumerate(dets):
                for j, t in enumerate(self.tracks):
                    if d.cls != t.cls:
                        continue
                    dist = _center_distance(d, t)
                    if dist < self.dist_gate_m:
                        cost[i, j] = dist
            row, col = linear_sum_assignment(cost)
            matched_d, matched_t = set(), set()
            for r, c in zip(row, col):
                if cost[r, c] >= 1e5:
                    continue
                trk = self.tracks[c]
                trk.hits += 1
                trk.time_since_update = 0
                trk.last_score = dets[r].score
                if trk.kf is not None:
                    z = np.array([dets[r].x, dets[r].y, dets[r].z, dets[r].theta,
                                  dets[r].l, dets[r].w, dets[r].h]).reshape(7, 1)
                    trk.kf.update(z)
                matched_d.add(r)
                matched_t.add(c)
                outputs.append((trk.track_id, dets[r]))
            unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        else:
            unmatched_d = list(range(len(dets)))

        # 3) Birth new tracks (AB3DMOT §III.C).
        for i in unmatched_d:
            tid = self._next_id
            self._next_id += 1
            self.tracks.append(TrackState(
                track_id=tid, cls=dets[i].cls, kf=_build_kf(dets[i]),
                last_score=dets[i].score,
            ))
            outputs.append((tid, dets[i]))

        # 4) Death (max_age miss).
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return outputs


# ---------------------------------------------------------------------------
# Driver: nuScenes-mini val loop
# ---------------------------------------------------------------------------


def iterate_val_keyframes(nusc_root: str):
    """Yield (sample_token, lidar_points, ego_pose) for nuScenes-mini val.

    Yields nothing in scaffold mode (data not mounted).
    """
    if NuScenes is None or not os.path.isdir(nusc_root):
        return
    nusc = NuScenes(version="v1.0-mini", dataroot=nusc_root, verbose=False)
    val_scenes = {"scene-0103", "scene-0916"}  # nuScenes-mini official val split
    for scene in nusc.scene:
        if scene["name"] not in val_scenes:
            continue
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = nusc.get("sample", sample_token)
            # TODO(hyunsu): load LiDAR sweep, transform to ego, return ego pose.
            yield sample_token, np.zeros((0, 5), dtype=np.float32), {"x": 0.0, "y": 0.0, "theta": 0.0}
            sample_token = sample["next"]


def run_baseline(args: argparse.Namespace) -> Dict:
    out_dir = Path(args.out_dir) / args.out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = CenterPointDetector(args.centerpoint_weights, device=args.device)
    tracker = AB3DMOTTracker()

    bev_frames: List[Dict] = []
    frame_idx = 0
    for sample_token, points, ego in iterate_val_keyframes(args.nusc_root):
        dets = detector(points)
        active = tracker.step(dets)
        bev_frames.append({
            "frameIdx": frame_idx,
            "ego": ego,
            "tracks": [
                {"id": tid, "cls": d.cls, "x": d.x, "y": d.y,
                 "w": d.w, "h": d.l, "theta": d.theta, "conf": d.score}
                for tid, d in active
            ],
        })
        frame_idx += 1

    # TODO(hyunsu): when data is mounted, compute metrics via
    # nuscenes.eval.tracking.evaluate.TrackingEval and overwrite the
    # simulated values in the run JSON.
    metrics = {"AMOTA": None, "AMOTP": None, "IDS": None}
    return {"bev_frames": bev_frames, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nusc-root", default="/data/nuscenes-mini")
    p.add_argument("--centerpoint-weights", default="weights/centerpoint_voxel01.pth")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--out-run-id", default="centerpoint-ab3dmot-nusc-mini-001")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


if __name__ == "__main__":  # pragma: no cover
    if _IMPORT_ERROR is not None:
        print(f"[scaffold] heavy deps missing ({_IMPORT_ERROR}); running in dry mode.")
    args = parse_args()
    result = run_baseline(args)
    print(json.dumps({"frames_written": len(result["bev_frames"]),
                      "metrics": result["metrics"]}, indent=2))
