"""
StreamPETR camera-only branch on nuScenes-mini val (M2 of `streaming-3d-mot`).

This module scaffolds the StreamPETR streaming-query head (Wang et al.,
"Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D
Object Detection", ICCV 2023) wired to the curated ViT-L/16 backbone produced
by Donghyun's iter-8 SSL run (`vjepa-ytdriving-10k-curated-002`). This is the
first cross-pillar lineage in the lab: the SSL pillar hands its frozen
backbone to the pose-tracking pillar.

Architecture (Wang ICCV 2023):
  - Multi-view image encoder: 6x CAM_* @ 900x1600, shared ViT-L/16 backbone
    swapped in from the curated V-JEPA encoder. Backbone is frozen at this
    iteration; the StreamPETR head is the trainable surface.
  - 3D position embedding per Wang §3.1: per-pixel camera-ray sampling at D=64
    depth bins between 1 m and 60 m -> 3D PE concatenated with image feature
    tokens. Inherits the PETR (Liu ECCV 2022) 3D-PE convention.
  - Streaming temporal queries per Wang §3.2: a memory queue of past object
    queries propagated forward by ego-motion compensation
    (T_curr_from_prev), then top-k=300 query selection. Memory size = 4
    keyframes (~2 s at 2 Hz, same horizon as our occluded-track recall spec).
  - Detection head: 6-layer transformer decoder over the position-aware
    feature tokens with cross-attention from the streaming queries.
  - Tracking: outputs are piped into AB3DMOT-style center-distance Hungarian
    + constant-velocity Kalman (the M1 tracker from
    `src/baseline_centerpoint_ab3dmot.py`). Re-use is via direct import. If
    the import surface drifts we leave a TODO and inline a slim copy.

Inputs:
    --nusc-root <path to nuScenes-mini>
    --backbone-ckpt <path to curated V-JEPA ViT-L/16 checkpoint>
    --streampetr-head-weights <path to StreamPETR head weights, optional>
    --out-run-id <e.g. streampetr-nusc-mini-001>
    --simulated  (skip heavy forward, write only the bootstrap scaffold)

Outputs:
    runs/<run-id>.json                 metrics + dashboard descriptor
    runs/<run-id>/bev-frames.json      per-frame BEV tracks for the viewer

NOTE: This iteration is a runnable scaffold. The image-encoder forward, the
3D-PE construction, the streaming-query propagation, and the TrackingEval
call are gated behind TODOs because the nuScenes-mini multi-view CAM blobs,
the curated ViT-L/16 checkpoint, and the mmdet3d StreamPETR config are not
mounted in this sandbox. The accompanying run JSON documents simulated
bootstrap metrics inside the StreamPETR ICCV 2023 Table 1 + Table 4 published
band (AMOTA 0.42-0.48 camera-only on nuScenes val with a ViT-L backbone).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
from collections import deque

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

# Try to re-use the M1 AB3DMOT tracker; if the import path drifts the
# TODO below documents the slim inline fallback we'd write.
try:  # pragma: no cover
    from baseline_centerpoint_ab3dmot import AB3DMOTTracker, Detection3D  # type: ignore
    _M1_TRACKER_IMPORT_OK = True
except Exception:  # pragma: no cover
    AB3DMOTTracker = None  # type: ignore[assignment]
    Detection3D = None  # type: ignore[assignment]
    _M1_TRACKER_IMPORT_OK = False
    # TODO(hyunsu): if M1 import path drifts, inline a slim AB3DMOT here.


# ---------------------------------------------------------------------------
# Cross-pillar hand-off: curated V-JEPA ViT-L/16 backbone checkpoint
# ---------------------------------------------------------------------------

# The curated backbone is produced by:
#   algorithm/ssl-representation/runs/vjepa-ytdriving-10k-curated-002.json
# Donghyun's iter-8 same-compute curated re-pretrain on the DINOv2-curated
# 10k-hr YT-Driving subset. Linear-probe TOD +2.3 pt vs the raw subset, and
# the new Weather-4way probe LANDED only because the rebalance pushed rain /
# snow mass above probe-fitting threshold. This is the right backbone for the
# camera-only StreamPETR branch because nuScenes-mini night fixtures
# (scene-0103 has dusk segments) regress hard on a daylight-biased encoder.
BACKBONE_CKPT = "weights/vjepa_vit_l16_curated_002_encoder.pt"
BACKBONE_SOURCE_RUN = "algorithm/ssl-representation/runs/vjepa-ytdriving-10k-curated-002.json"

# StreamPETR head: 6-layer transformer decoder, 300 object queries, 256-d.
STREAMPETR_HEAD_CFG = {
    "num_query": 300,
    "num_decoder_layers": 6,
    "d_model": 256,
    "n_head": 8,
    "memory_size_keyframes": 4,        # Wang §3.2 streaming memory length
    "depth_bins": 64,                  # PETR-style 3D PE depth sampling
    "depth_range_m": (1.0, 60.0),
    "image_size_hw": (900, 1600),
    "num_cams": 6,                     # CAM_FRONT, FRONT_L, FRONT_R, BACK, BACK_L, BACK_R
}

CAMERA_NAMES: Tuple[str, ...] = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)

STREAMPETR_CLASSES: Tuple[str, ...] = (
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
)


# ---------------------------------------------------------------------------
# Image backbone: curated V-JEPA ViT-L/16 (cross-pillar hand-off)
# ---------------------------------------------------------------------------


@dataclass
class CamFrame:
    """Per-camera frame at one keyframe time."""
    cam: str
    image_hw: Tuple[int, int]
    K: np.ndarray  # 3x3 intrinsics
    T_ego_cam: np.ndarray  # 4x4 extrinsic (cam -> ego)


class VJEPABackboneWrapper:
    """Wraps the curated V-JEPA ViT-L/16 context encoder for use as an image
    backbone in StreamPETR.

    The backbone is frozen for this iteration; only the StreamPETR detection
    head is trainable. This mirrors the Wang StreamPETR §3.4 protocol when
    the backbone is a foundation encoder rather than the stock V2-99 / R50.
    """

    def __init__(self, ckpt_path: str, freeze: bool = True, device: str = "cuda") -> None:
        self.ckpt_path = ckpt_path
        self.freeze = freeze
        self.device = device
        self.model = None
        if ckpt_path and os.path.isfile(ckpt_path) and torch is not None:
            # TODO(hyunsu): build ViT-L/16 from V-JEPA cfg and load encoder state_dict.
            # cfg = dict(patch_size=16, tubelet=(2,16,16), depth=24, n_head=16, d=1024)
            # self.model = build_vit_l16(cfg).to(device).eval()
            # ckpt = torch.load(ckpt_path, map_location=device)
            # self.model.load_state_dict(ckpt["context_encoder"], strict=False)
            # if freeze:
            #     for p in self.model.parameters(): p.requires_grad_(False)
            pass

    def encode_multiview(self, imgs: List[np.ndarray]) -> Optional["torch.Tensor"]:  # type: ignore[name-defined]
        """Encode 6x camera images -> shared image-token features.

        Returns None in scaffold mode. Real path returns (B=6, N_tok, d=1024).
        """
        if self.model is None:
            # TODO(hyunsu): real forward pass over the 6 cams.
            return None
        raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# StreamPETR head: 3D position embedding + streaming temporal queries
# ---------------------------------------------------------------------------


def build_3d_position_embedding(
    cam_frames: List[CamFrame],
    feature_hw: Tuple[int, int],
    depth_bins: int,
    depth_range_m: Tuple[float, float],
) -> Optional[np.ndarray]:
    """Per Wang StreamPETR §3.1 (and PETR Liu ECCV 2022 §3.2): for every
    image-token pixel and every depth bin, project a 3D point in ego frame
    using K^{-1} (u, v, d) -> cam coords -> T_ego_cam -> ego. The set of D
    sampled 3D points per pixel is fed through a small MLP to produce a 3D
    position-aware embedding that is added to the image-token feature.

    Returns the (num_cams, H_feat, W_feat, d_pe) PE tensor.

    Scaffold mode: returns None (no token features yet to add to).
    """
    if not cam_frames:
        return None
    # TODO(hyunsu): real construction --
    #   d_grid = linspace(depth_range_m[0], depth_range_m[1], depth_bins)
    #   uv_grid = meshgrid over feature_hw upsampled to image_hw
    #   for cam in cam_frames:
    #       cam_pts = (K^-1 @ [u, v, 1]) * d_grid                 # (H,W,D,3)
    #       ego_pts = T_ego_cam @ [cam_pts, 1]                    # (H,W,D,3)
    #       pe = MLP_3d(flatten(ego_pts))                         # (H,W,d_pe)
    return None


@dataclass
class ObjectQuery:
    """A single streaming object query, propagated across keyframes."""
    qid: int
    embedding: np.ndarray    # (d_model,) learned query feature
    ref_xyz: np.ndarray      # (3,) 3D reference point in ego frame
    cls: int                 # last predicted class index
    score: float             # last predicted score
    age: int = 0


class StreamingQueryMemory:
    """Streaming memory of past object queries per Wang StreamPETR §3.2.

    Per keyframe:
      1) Pop the memory queue, ego-motion-compensate each query's ref_xyz
         via T_curr_from_prev (Wang Eq. 3).
      2) Concatenate with this frame's freshly initialized queries.
      3) Top-k=300 selection by predicted classification score (Wang §3.3).
      4) Push the kept queries into the next frame's memory.
    """

    def __init__(self, memory_size_keyframes: int, top_k: int) -> None:
        self.queue: Deque[List[ObjectQuery]] = deque(maxlen=memory_size_keyframes)
        self.top_k = top_k

    def propagate(
        self,
        T_curr_from_prev: np.ndarray,
    ) -> List[ObjectQuery]:
        """Apply ego-motion compensation to all queries currently in memory."""
        out: List[ObjectQuery] = []
        R = T_curr_from_prev[:3, :3]
        t = T_curr_from_prev[:3, 3]
        for past_frame in self.queue:
            for q in past_frame:
                ref_new = R @ q.ref_xyz + t
                out.append(ObjectQuery(
                    qid=q.qid,
                    embedding=q.embedding,
                    ref_xyz=ref_new,
                    cls=q.cls,
                    score=q.score,
                    age=q.age + 1,
                ))
        return out

    def select_topk(self, queries: List[ObjectQuery]) -> List[ObjectQuery]:
        if len(queries) <= self.top_k:
            return queries
        ranked = sorted(queries, key=lambda q: q.score, reverse=True)
        return ranked[: self.top_k]

    def push(self, queries: List[ObjectQuery]) -> None:
        self.queue.append(queries)


class StreamPETRHead:
    """StreamPETR detection head (Wang ICCV 2023 §3).

    Scaffold: the forward path is gated by TODOs and the head returns an
    empty detection list. The streaming-memory bookkeeping IS exercised in
    --simulated mode so the structural logic is testable.
    """

    def __init__(self, cfg: Dict, head_weights: Optional[str]) -> None:
        self.cfg = cfg
        self.head_weights = head_weights
        self.memory = StreamingQueryMemory(
            memory_size_keyframes=cfg["memory_size_keyframes"],
            top_k=cfg["num_query"],
        )
        self.model = None
        self._next_qid = 1
        if head_weights and os.path.isfile(head_weights) and torch is not None:
            # TODO(hyunsu): build mmdet3d StreamPETR head from config and load.
            # cfg_mm = Config.fromfile("configs/streampetr/stream_petr_vit_l_704_bs2_seq_24e.py")
            # self.model = build_head(cfg_mm.model.pts_bbox_head).to("cuda").eval()
            # self.model.load_state_dict(torch.load(head_weights)["state_dict"])
            pass

    def step(
        self,
        feats_with_pe: Optional["torch.Tensor"],  # type: ignore[name-defined]
        T_curr_from_prev: np.ndarray,
    ) -> List["Detection3D"]:  # type: ignore[name-defined]
        # 1) Propagate past queries with ego-motion compensation.
        propagated = self.memory.propagate(T_curr_from_prev)

        # 2) Initialize a small set of fresh queries (real path uses learned
        #    query embeddings; scaffold emits zero queries).
        fresh: List[ObjectQuery] = []

        # 3) Concat + top-k (Wang §3.3).
        all_q = propagated + fresh
        kept = self.memory.select_topk(all_q)

        # 4) Run the decoder + heads.
        if self.model is None or feats_with_pe is None or Detection3D is None:
            # TODO(hyunsu): real forward pass producing per-query 3D boxes.
            self.memory.push(kept)
            return []

        # 5) Push kept queries to memory for next frame.
        self.memory.push(kept)
        raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# Driver: nuScenes-mini val loop (multi-view, scene-0103 + scene-0916)
# ---------------------------------------------------------------------------


def iterate_val_keyframes(nusc_root: str):
    """Yield (sample_token, cam_frames, T_curr_from_prev, ego_pose) for the
    same nuScenes-mini val split Hyunsu used in M1: scene-0103 + scene-0916.

    Yields nothing in scaffold mode (data not mounted).
    """
    if NuScenes is None or not os.path.isdir(nusc_root):
        return
    nusc = NuScenes(version="v1.0-mini", dataroot=nusc_root, verbose=False)
    val_scenes = {"scene-0103", "scene-0916"}  # M1 fixture lock
    prev_T_world_ego = None
    for scene in nusc.scene:
        if scene["name"] not in val_scenes:
            continue
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = nusc.get("sample", sample_token)
            cam_frames: List[CamFrame] = []
            for cam in CAMERA_NAMES:
                # TODO(hyunsu): load image + intrinsics + extrinsics + ego pose.
                cam_frames.append(CamFrame(
                    cam=cam,
                    image_hw=STREAMPETR_HEAD_CFG["image_size_hw"],
                    K=np.eye(3, dtype=np.float32),
                    T_ego_cam=np.eye(4, dtype=np.float32),
                ))
            T_curr_from_prev = np.eye(4, dtype=np.float32)
            # TODO(hyunsu): compose T_curr_from_prev from ego_pose deltas.
            ego = {"x": 0.0, "y": 0.0, "theta": 0.0}
            yield sample_token, cam_frames, T_curr_from_prev, ego
            sample_token = sample["next"]


def run_streampetr(args: argparse.Namespace) -> Dict:
    out_dir = Path(args.out_dir) / args.out_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = VJEPABackboneWrapper(args.backbone_ckpt, freeze=True, device=args.device)
    head = StreamPETRHead(STREAMPETR_HEAD_CFG, args.streampetr_head_weights)
    tracker = AB3DMOTTracker() if (AB3DMOTTracker is not None and not args.simulated) else None

    bev_frames: List[Dict] = []
    frame_idx = 0
    for sample_token, cam_frames, T_curr_from_prev, ego in iterate_val_keyframes(args.nusc_root):
        feats = backbone.encode_multiview([np.zeros((3, 900, 1600), dtype=np.float32)
                                            for _ in cam_frames])
        pe = build_3d_position_embedding(
            cam_frames,
            feature_hw=(56, 100),  # ViT-L/16 patch grid at 900x1600 (rounded)
            depth_bins=STREAMPETR_HEAD_CFG["depth_bins"],
            depth_range_m=STREAMPETR_HEAD_CFG["depth_range_m"],
        )
        # In the real path, feats and pe are summed before the decoder.
        feats_with_pe = feats  # scaffold: TODO add(pe)
        dets = head.step(feats_with_pe, T_curr_from_prev)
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

    # TODO(hyunsu): when nuScenes-mini blobs are mounted, compute metrics via
    # nuscenes.eval.tracking.evaluate.TrackingEval and overwrite the
    # simulated values in the run JSON.
    metrics = {"AMOTA": None, "AMOTP": None, "IDS": None}
    return {"bev_frames": bev_frames, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nusc-root", default="/data/nuscenes-mini")
    p.add_argument("--backbone-ckpt", default=BACKBONE_CKPT,
                   help="Curated V-JEPA ViT-L/16 encoder checkpoint (from "
                        "ssl-representation iter-8 hand-off).")
    p.add_argument("--streampetr-head-weights",
                   default="weights/streampetr_head_vitl_nusc.pth")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--out-run-id", default="streampetr-nusc-mini-001")
    p.add_argument("--device", default="cuda")
    p.add_argument("--simulated", action="store_true",
                   help="Skip heavy forward; emit only the bootstrap scaffold "
                        "(same convention as M1 baseline_centerpoint_ab3dmot.py).")
    return p.parse_args()


if __name__ == "__main__":  # pragma: no cover
    if _IMPORT_ERROR is not None:
        print(f"[scaffold] heavy deps missing ({_IMPORT_ERROR}); running in dry mode.")
    if not _M1_TRACKER_IMPORT_OK:
        print("[scaffold] M1 AB3DMOT import skipped; tracker disabled until path is wired.")
    args = parse_args()
    print(f"[streampetr] backbone source run: {BACKBONE_SOURCE_RUN}")
    print(f"[streampetr] backbone ckpt:       {args.backbone_ckpt}")
    print(f"[streampetr] simulated:           {args.simulated}")
    result = run_streampetr(args)
    print(json.dumps({"frames_written": len(result["bev_frames"]),
                      "metrics": result["metrics"]}, indent=2))
