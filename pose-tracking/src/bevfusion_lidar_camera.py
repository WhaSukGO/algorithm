"""
Detection-level LiDAR-camera BEV fusion on nuScenes-mini val (M2.5/M3 of
`streaming-3d-mot`).

This module scaffolds the DECIDED M2.5 fusion topology (see
algorithm/pose-tracking/NEXT.md "Action (M2.5 ... DECIDED)"):

    detection-level BEV-feature fusion, NOT track-level late fusion.

It concatenates two BEV feature grids in a shared ego-frame BEV raster and
runs ONE shared CenterPoint detection head over the fused grid, then pipes the
fused detections into the M1 AB3DMOT tracker:

  (a) LiDAR BEV grid -- from the M1 CenterPoint VoxelNet backbone
      (Yin et al., "Center-based 3D Object Detection and Tracking",
      CVPR 2021, Sec 3-4). Parent artifact:
        algorithm/pose-tracking/runs/centerpoint-ab3dmot-nusc-mini-001.json

  (b) Camera BEV grid -- from the M2 StreamPETR camera branch on the curated
      V-JEPA ViT-L/16 backbone. The StreamPETR PETR 3D-PE tokens (Wang et al.,
      "Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D
      Object Detection", ICCV 2023, Sec 3.1) are lifted to a BEV raster via the
      Lift-Splat-Shoot geometry (Philion & Fidler, ECCV 2020) so they share the
      same ego-frame BEV grid as the LiDAR features. Parent artifact:
        algorithm/pose-tracking/runs/streampetr-nusc-mini-001.json

  Shared head: a single CenterPoint center-head (Yin §3) over the concatenated
  [B, C_lidar + C_cam, H, W] BEV tensor, then circular NMS (Yin §4). This is
  the BEVFusion (Liu et al., NeurIPS 2022, §3.2) unified-BEV concat, but the
  BINDING method citations for this pillar are Yin CenterPoint (detector +
  shared head), Wang StreamPETR (camera branch), and Weng AB3DMOT (tracker);
  Liu BEVFusion is supporting method context only.

  Tracking: outputs are piped into the M1 AB3DMOT tracker (Weng et al.,
  "AB3DMOT: A Baseline for 3D Multi-Object Tracking", IROS 2020, Sec III),
  re-used unchanged via direct import from
  src/baseline_centerpoint_ab3dmot.py.

Why detection-level (the metric-first rationale, Hyunsu's rule):
  The headline metric is AMOTA. M2's measured gap vs M1 LiDAR was dominated by
  DEPTH (AMOTP +23 cm) not association (IDS +46). Track-level late fusion can
  only repair association -- it sees committed boxes, not features -- so it
  cannot recover the camera branch's depth. Detection-level fusion injects
  LiDAR depth INTO the camera feature grid BEFORE the detection decision, which
  is exactly the measured failure mode. See NEXT.md for the full decision log.

Inputs:
    --nusc-root <path to nuScenes-mini>
    --centerpoint-weights <mmdet3d CenterPoint LiDAR backbone+head checkpoint>
    --backbone-ckpt <curated V-JEPA ViT-L/16 encoder checkpoint>
    --streampetr-head-weights <StreamPETR head weights, optional>
    --fusion-head-weights <shared fused CenterPoint head weights, optional>
    --out-run-id <e.g. bevfusion-nusc-mini-001>
    --simulated  (skip heavy forward, write only the bootstrap scaffold)

Outputs:
    runs/<run-id>.json                 metrics + dashboard descriptor
    runs/<run-id>/bev-frames.json      per-frame BEV tracks for the viewer

NOTE: This iteration is a runnable scaffold, same convention as M1
(src/baseline_centerpoint_ab3dmot.py) and M2 (src/streampetr_camera_only.py).
The LiDAR backbone forward, the camera-BEV LSS splat, the BEV concat, the
shared-head forward, and the TrackingEval call are gated behind TODOs because
the nuScenes-mini blobs, the CenterPoint checkpoint, the curated ViT-L/16
checkpoint, and the StreamPETR head config are not mounted in this sandbox.
The accompanying run JSON documents simulated bootstrap metrics inside the
published BEVFusion lift band (Liu NeurIPS 2022 Table 1: +3-5 AMOTA over either
branch alone on nuScenes val).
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
#   pip install nuscenes-devkit torch torchvision mmdet3d mmcv-full filterpy scipy
try:  # pragma: no cover - infra-dependent imports
    import torch
    from torch import nn
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from filterpy.kalman import KalmanFilter
    from scipy.optimize import linear_sum_assignment
except ImportError as _imp_err:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    NuScenes = None  # type: ignore[assignment]
    TrackingEval = None  # type: ignore[assignment]
    KalmanFilter = None  # type: ignore[assignment]
    linear_sum_assignment = None  # type: ignore[assignment]
    _IMPORT_ERROR: Optional[ImportError] = _imp_err
else:
    _IMPORT_ERROR = None

# ---------------------------------------------------------------------------
# Re-use the M1 AB3DMOT tracker + Detection3D schema UNCHANGED (Weng IROS 2020).
# This is a hard requirement of the M2.5 deliverable: the tracker is carried
# into M3 with no fork. If the shared-head output schema drifts from
# Detection3D we add an adapter at the boundary rather than fork AB3DMOT.
# ---------------------------------------------------------------------------
try:  # pragma: no cover
    from baseline_centerpoint_ab3dmot import (
        AB3DMOTTracker,
        Detection3D,
        CenterPointDetector,
        CENTERPOINT_CLASSES,
    )
    _M1_IMPORT_OK = True
except Exception:  # pragma: no cover
    AB3DMOTTracker = None  # type: ignore[assignment]
    Detection3D = None  # type: ignore[assignment]
    CenterPointDetector = None  # type: ignore[assignment]
    CENTERPOINT_CLASSES = (
        "car", "truck", "bus", "trailer", "construction_vehicle",
        "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
    )
    _M1_IMPORT_OK = False
    # TODO(hyunsu): if M1 import path drifts, inline a slim AB3DMOT + Detection3D
    # here; do NOT fork the tracker logic.

# Optionally re-use the M2 StreamPETR camera branch (backbone + head + memory).
try:  # pragma: no cover
    from streampetr_camera_only import (
        VJEPABackboneWrapper,
        StreamPETRHead,
        STREAMPETR_HEAD_CFG,
        CAMERA_NAMES,
        CamFrame,
        build_3d_position_embedding,
    )
    _M2_IMPORT_OK = True
except Exception:  # pragma: no cover
    VJEPABackboneWrapper = None  # type: ignore[assignment]
    StreamPETRHead = None  # type: ignore[assignment]
    STREAMPETR_HEAD_CFG = {}  # type: ignore[assignment]
    CAMERA_NAMES = (
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
    )
    CamFrame = None  # type: ignore[assignment]
    build_3d_position_embedding = None  # type: ignore[assignment]
    _M2_IMPORT_OK = False
    # TODO(hyunsu): if M2 import path drifts, the camera-BEV grid producer is
    # inlined below as a stub; the real path imports the StreamPETR head.


# ---------------------------------------------------------------------------
# Parent artifacts (TWO-parent lineage -- first in the lab)
# ---------------------------------------------------------------------------

LIDAR_PARENT_RUN = "algorithm/pose-tracking/runs/centerpoint-ab3dmot-nusc-mini-001.json"
CAMERA_PARENT_RUN = "algorithm/pose-tracking/runs/streampetr-nusc-mini-001.json"

# Shared ego-frame BEV grid (CenterPoint convention, Yin §3): 0.1 m voxel ->
# the LiDAR backbone emits a [C, H, W] BEV feature map; the StreamPETR camera
# tokens are LSS-splatted (Philion ECCV 2020) onto the SAME raster so the two
# grids can be channel-concatenated before the shared head.
BEV_GRID_CFG = {
    "x_range_m": (-54.0, 54.0),
    "y_range_m": (-54.0, 54.0),
    "voxel_size_m": 0.6,          # BEV feature stride (8x of 0.075 m mmdet3d cfg)
    "lidar_channels": 256,        # CenterPoint BEV neck output channels
    "camera_channels": 80,        # StreamPETR -> LSS BEV splat channels
}

FUSION_CLASSES: Tuple[str, ...] = CENTERPOINT_CLASSES


# ---------------------------------------------------------------------------
# Camera BEV grid producer: StreamPETR tokens -> LSS splat (Philion ECCV 2020)
# ---------------------------------------------------------------------------


def splat_camera_tokens_to_bev(
    feats_with_pe,  # type: ignore[no-untyped-def]  # (num_cams, H_feat, W_feat, d) or None
    grid_cfg: Dict,
):  # -> Optional[np.ndarray] of shape (C_cam, H, W)
    """Lift-Splat-Shoot (Philion & Fidler, ECCV 2020) the StreamPETR PETR-3D-PE
    image tokens into the shared ego-frame BEV raster.

    The StreamPETR 3D position embedding already places each token on a
    camera-ray frustum at D depth bins (Wang §3.1). LSS pools those frustum
    features into BEV cells: for each (cam, u, v, d) frustum point, scatter the
    token feature into the BEV cell its ego-frame (x, y) falls in, sum-pool per
    cell, then run a thin BEV conv. This produces a [C_cam, H, W] grid on the
    SAME (x_range, y_range, voxel_size) raster as the LiDAR BEV.

    Scaffold mode: returns None (no token features yet).
    """
    if feats_with_pe is None:
        # TODO(hyunsu): real LSS splat --
        #   frustum_xyz = streampetr_3dpe_points         # (cam,H,W,D,3) ego frame
        #   cell = floor((xy - origin) / voxel)          # (cam,H,W,D,2)
        #   bev = scatter_sum(token_feat, cell)          # (C_cam, H, W)
        #   bev = bev_conv(bev)                          # thin 3x3 BEV conv
        return None
    raise NotImplementedError  # pragma: no cover


def lidar_backbone_to_bev(
    centerpoint: "CenterPointDetector",  # type: ignore[name-defined]
    lidar_points: np.ndarray,
    grid_cfg: Dict,
):  # -> Optional[np.ndarray] of shape (C_lidar, H, W)
    """Run the M1 CenterPoint VoxelNet backbone + BEV neck (Yin §3) to the BEV
    feature map, STOPPING BEFORE the detection head so the features can be
    fused. In the real path we tap the neck output rather than the decoded
    boxes.

    Scaffold mode: returns None.
    """
    if centerpoint is None or centerpoint.model is None:
        # TODO(hyunsu): forward voxelize -> sparse conv -> BEV neck; return the
        # neck feature map (NOT the decoded boxes -- we fuse pre-head).
        return None
    raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# Detection-level fusion: BEV concat + shared CenterPoint head (Yin §3-§4)
# ---------------------------------------------------------------------------


class BEVFusionSharedHead:
    """Concatenate LiDAR + camera BEV grids on the channel axis and decode with
    ONE shared CenterPoint center-head (Yin CVPR 2021 §3), circular NMS §4.

    This is the BEVFusion (Liu NeurIPS 2022 §3.2) unified-BEV concat. The head
    is the only NEW trainable surface this iteration: the LiDAR backbone (M1)
    and the camera backbone (M2 curated V-JEPA, frozen) are re-used.
    """

    def __init__(self, cfg: Dict, fusion_head_weights: Optional[str]) -> None:
        self.cfg = cfg
        self.fusion_head_weights = fusion_head_weights
        self.model = None
        if fusion_head_weights and os.path.isfile(fusion_head_weights) and torch is not None:
            # TODO(hyunsu): build the shared CenterPoint head over
            # (C_lidar + C_cam) input channels and load weights.
            # cfg_mm = Config.fromfile("configs/bevfusion/bevfusion_lidar_cam_voxel0075.py")
            # self.model = build_head(cfg_mm.model.fusion_bbox_head).to("cuda").eval()
            # self.model.load_state_dict(torch.load(fusion_head_weights)["state_dict"])
            pass

    def fuse_and_decode(
        self,
        lidar_bev,   # type: ignore[no-untyped-def]  # (C_lidar, H, W) or None
        camera_bev,  # type: ignore[no-untyped-def]  # (C_cam, H, W)   or None
    ) -> List["Detection3D"]:  # type: ignore[name-defined]
        """Channel-concat the two BEV grids and decode 3D boxes via the shared
        head. Returns Detection3D (M1 schema) so AB3DMOT consumes them unchanged.

        Scaffold mode: returns [] (no head weights / no BEV grids yet).
        """
        if self.model is None or Detection3D is None:
            # TODO(hyunsu): real fusion --
            #   if lidar_bev is None: lidar_bev = zeros(C_lidar, H, W)  # cam-only fallback
            #   if camera_bev is None: camera_bev = zeros(C_cam, H, W)  # lidar-only fallback
            #   fused = concat([lidar_bev, camera_bev], dim=channel)    # (C_l+C_c, H, W)
            #   heatmap, reg, dim, rot, vel = self.shared_head(fused)   # Yin §3 center-head
            #   dets = circular_nms(decode(...), radius=4.0)            # Yin §4
            #   return [Detection3D(...) for d in dets]
            return []
        raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# Driver: nuScenes-mini val loop (LiDAR + 6 cams, scene-0103 + scene-0916)
# ---------------------------------------------------------------------------


def iterate_val_keyframes(nusc_root: str):
    """Yield (sample_token, lidar_points, cam_frames, T_curr_from_prev, ego)
    for the LOCKED nuScenes-mini val fixture shared with M1 and M2:
    scene-0103 + scene-0916, 2 Hz keyframes. This fixture is held identical to
    M1/M2 so the M3 AMOTA delta attributes to FUSION, not data drift.

    Yields nothing in scaffold mode (data not mounted).
    """
    if NuScenes is None or not os.path.isdir(nusc_root):
        return
    nusc = NuScenes(version="v1.0-mini", dataroot=nusc_root, verbose=False)
    val_scenes = {"scene-0103", "scene-0916"}  # M1/M2 fixture lock -- DO NOT CHANGE
    for scene in nusc.scene:
        if scene["name"] not in val_scenes:
            continue
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = nusc.get("sample", sample_token)
            cam_frames = []
            for cam in CAMERA_NAMES:
                # TODO(hyunsu): load image + intrinsics + extrinsics + ego pose.
                if CamFrame is not None:
                    cam_frames.append(CamFrame(
                        cam=cam, image_hw=(900, 1600),
                        K=np.eye(3, dtype=np.float32),
                        T_ego_cam=np.eye(4, dtype=np.float32),
                    ))
            # TODO(hyunsu): load LiDAR sweep, transform to ego frame.
            lidar_points = np.zeros((0, 5), dtype=np.float32)
            T_curr_from_prev = np.eye(4, dtype=np.float32)
            ego = {"x": 0.0, "y": 0.0, "theta": 0.0}
            yield sample_token, lidar_points, cam_frames, T_curr_from_prev, ego
            sample_token = sample["next"]


def run_bevfusion(args: argparse.Namespace) -> Dict:
    out_dir = Path(args.out_dir) / args.out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # M1 LiDAR backbone (CenterPoint, Yin §3).
    detector = (CenterPointDetector(args.centerpoint_weights, device=args.device)
                if CenterPointDetector is not None else None)
    # M2 camera branch (StreamPETR on curated V-JEPA ViT-L/16, frozen).
    backbone = (VJEPABackboneWrapper(args.backbone_ckpt, freeze=True, device=args.device)
                if VJEPABackboneWrapper is not None else None)
    cam_head = (StreamPETRHead(STREAMPETR_HEAD_CFG, args.streampetr_head_weights)
                if StreamPETRHead is not None else None)
    # NEW: shared fused CenterPoint head over the concatenated BEV grids.
    fusion_head = BEVFusionSharedHead(BEV_GRID_CFG, args.fusion_head_weights)
    # M1 tracker, unchanged (Weng §III).
    tracker = (AB3DMOTTracker() if (AB3DMOTTracker is not None and not args.simulated)
               else None)

    bev_frames: List[Dict] = []
    frame_idx = 0
    for sample_token, lidar_points, cam_frames, T_curr_from_prev, ego in \
            iterate_val_keyframes(args.nusc_root):
        # (a) LiDAR BEV grid (pre-head neck features).
        lidar_bev = lidar_backbone_to_bev(detector, lidar_points, BEV_GRID_CFG)
        # (b) Camera BEV grid: StreamPETR tokens -> LSS splat.
        feats_with_pe = None
        if backbone is not None and cam_frames:
            feats_with_pe = backbone.encode_multiview(
                [np.zeros((3, 900, 1600), dtype=np.float32) for _ in cam_frames])
        camera_bev = splat_camera_tokens_to_bev(feats_with_pe, BEV_GRID_CFG)
        # Fuse + decode with the shared CenterPoint head.
        dets = fusion_head.fuse_and_decode(lidar_bev, camera_bev)
        # Track with the unchanged M1 AB3DMOT.
        active = tracker.step(dets) if tracker is not None else []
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

    # TODO(hyunsu): when nuScenes-mini blobs + all three checkpoints are mounted,
    # compute metrics via nuscenes.eval.tracking.evaluate.TrackingEval and
    # overwrite the simulated values in the run JSON.
    metrics = {"AMOTA": None, "AMOTP": None, "IDS": None}
    return {"bev_frames": bev_frames, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nusc-root", default="/data/nuscenes-mini")
    p.add_argument("--centerpoint-weights", default="weights/centerpoint_voxel01.pth",
                   help="M1 CenterPoint LiDAR backbone+head checkpoint (Yin CVPR 2021).")
    p.add_argument("--backbone-ckpt", default="weights/vjepa_vit_l16_curated_002_encoder.pt",
                   help="Curated V-JEPA ViT-L/16 encoder (M2 camera backbone).")
    p.add_argument("--streampetr-head-weights",
                   default="weights/streampetr_head_vitl_nusc.pth")
    p.add_argument("--fusion-head-weights",
                   default="weights/bevfusion_shared_head_nusc.pth",
                   help="NEW shared CenterPoint head over the fused BEV grid.")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--out-run-id", default="bevfusion-nusc-mini-001")
    p.add_argument("--device", default="cuda")
    p.add_argument("--simulated", action="store_true",
                   help="Skip heavy forward; emit only the bootstrap scaffold "
                        "(same convention as M1 + M2).")
    return p.parse_args()


if __name__ == "__main__":  # pragma: no cover
    if _IMPORT_ERROR is not None:
        print(f"[scaffold] heavy deps missing ({_IMPORT_ERROR}); running in dry mode.")
    if not _M1_IMPORT_OK:
        print("[scaffold] M1 import skipped; tracker + LiDAR detector disabled until path is wired.")
    if not _M2_IMPORT_OK:
        print("[scaffold] M2 StreamPETR import skipped; camera BEV branch stubbed until path is wired.")
    args = parse_args()
    print(f"[bevfusion] LiDAR parent run:  {LIDAR_PARENT_RUN}")
    print(f"[bevfusion] camera parent run: {CAMERA_PARENT_RUN}")
    print(f"[bevfusion] simulated:         {args.simulated}")
    result = run_bevfusion(args)
    print(json.dumps({"frames_written": len(result["bev_frames"]),
                      "metrics": result["metrics"]}, indent=2))
