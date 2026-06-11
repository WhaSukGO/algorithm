"""Run CenterPoint inference on the nuScenes-mini val split.

Produces a single pickle:
    {
      sample_token: {
        "detections": [ {cls, x, y, z, w, l, h, theta, vx, vy, conf}  ← GLOBAL frame ],
        "ego_translation": [x, y, z],     # global frame, for BEV transform back
        "ego_rotation":    [w, x, y, z],  # quaternion (global -> ego is the inverse)
      }
    }

All detection coordinates are in the **global nuScenes frame** — required
by TrackingEval and by AB3DMOT (otherwise the moving ego makes constant-
velocity Kalman tracks meaningless).
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import torch
    from pyquaternion import Quaternion
    from mmdet3d.apis import init_model, inference_detector
    from nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
except ImportError as exc:  # pragma: no cover - runtime check only.
    print(f"[run_inference] missing runtime deps: {exc}", file=sys.stderr)
    print("                run this script INSIDE the container.", file=sys.stderr)
    if "--help" not in sys.argv and "-h" not in sys.argv:
        sys.exit(127)


def resolve_val_samples(nusc, version: str) -> list[str]:
    splits = create_splits_scenes()
    key = "mini_val" if version == "v1.0-mini" else "val"
    val_scene_names = set(splits[key])
    sample_tokens: list[str] = []
    for scene in nusc.scene:
        if scene["name"] not in val_scene_names:
            continue
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample_tokens.append(sample_token)
            sample_token = nusc.get("sample", sample_token)["next"]
    return sample_tokens


def build_T_global_lidar(nusc, sample_data_token: str):
    """4x4 SE(3) taking LiDAR-frame points to global frame.

    Composition:  T_global_lidar = T_global_ego @ T_ego_lidar
    """
    sd = nusc.get("sample_data", sample_data_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])

    T_ego_lidar = np.eye(4)
    T_ego_lidar[:3, :3] = Quaternion(cs["rotation"]).rotation_matrix
    T_ego_lidar[:3, 3] = np.array(cs["translation"])

    T_global_ego = np.eye(4)
    T_global_ego[:3, :3] = Quaternion(ep["rotation"]).rotation_matrix
    T_global_ego[:3, 3] = np.array(ep["translation"])

    return T_global_ego @ T_ego_lidar, ep


def transform_box_to_global(
    x: float, y: float, z: float, theta: float, vx: float, vy: float,
    T_global_lidar: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    R = T_global_lidar[:3, :3]
    t = T_global_lidar[:3, 3]

    center_g = R @ np.array([x, y, z]) + t

    q_box_in_lidar = Quaternion(axis=[0.0, 0.0, 1.0], angle=theta)
    q_lidar_to_global = Quaternion(matrix=R)
    q_box_in_global = q_lidar_to_global * q_box_in_lidar
    yaw_g = q_box_in_global.yaw_pitch_roll[0]  # rotation about global Z

    v_g = R @ np.array([vx, vy, 0.0])  # velocity is rotation-only

    return (float(center_g[0]), float(center_g[1]), float(center_g[2]),
            float(yaw_g), float(v_g[0]), float(v_g[1]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CenterPoint inference -> detections.pkl (global frame)")
    p.add_argument("--data", type=Path, required=True, help="nuScenes root (parent of v1.0-mini/)")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--split", default="val", choices=["val"])
    p.add_argument("--weights", type=Path, required=True, help="CenterPoint .pth")
    p.add_argument("--config", type=Path, required=True, help="mmdet3d config matching the weights")
    p.add_argument("--out", type=Path, required=True, help="Output detections.pkl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--score-thresh", type=float, default=0.10,
                   help="Drop detections below this score (CenterPoint default 0.1)")
    args = p.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading nuScenes {args.version} from {args.data}")
    nusc = NuScenes(version=args.version, dataroot=str(args.data / args.version), verbose=False)
    samples = resolve_val_samples(nusc, args.version)
    print(f"[init] {len(samples)} val samples")

    print(f"[init] loading CenterPoint from {args.weights}")
    model = init_model(str(args.config), str(args.weights), device=args.device)

    results: dict[str, dict] = {}
    t0 = time.time()
    for i, sample_token in enumerate(samples):
        sample = nusc.get("sample", sample_token)
        lidar_token = sample["data"]["LIDAR_TOP"]
        lidar_path = str(args.data / args.version / nusc.get("sample_data", lidar_token)["filename"])

        T_global_lidar, ep = build_T_global_lidar(nusc, lidar_token)

        result, _ = inference_detector(model, lidar_path)

        pred = result.pred_instances_3d
        boxes = pred.bboxes_3d.tensor.cpu().numpy()  # (N, 9) in LiDAR frame
        scores = pred.scores_3d.cpu().numpy()
        labels = pred.labels_3d.cpu().numpy()
        cls_names = model.dataset_meta["classes"]

        det_list = []
        for b, s, l in zip(boxes, scores, labels):
            if s < args.score_thresh:
                continue
            x, y, z, w_, l_, h_, theta = b[:7]
            vx, vy = (b[7], b[8]) if len(b) >= 9 else (0.0, 0.0)
            x_g, y_g, z_g, theta_g, vx_g, vy_g = transform_box_to_global(
                float(x), float(y), float(z), float(theta),
                float(vx), float(vy), T_global_lidar,
            )
            det_list.append({
                "cls": cls_names[int(l)],
                "x": x_g, "y": y_g, "z": z_g,
                "w": float(w_), "l": float(l_), "h": float(h_),
                "theta": theta_g,
                "vx": vx_g, "vy": vy_g,
                "conf": float(s),
            })

        results[sample_token] = {
            "detections": det_list,
            "ego_translation": list(map(float, ep["translation"])),
            "ego_rotation": list(map(float, ep["rotation"])),  # [w, x, y, z]
        }

        if (i + 1) % 10 == 0 or i == len(samples) - 1:
            dt = time.time() - t0
            print(f"[infer] {i+1}/{len(samples)} samples · {dt:.1f}s elapsed · {(i+1)/max(dt,1e-3):.2f} samples/s")

    with args.out.open("wb") as f:
        pickle.dump(results, f)
    total_dets = sum(len(v["detections"]) for v in results.values())
    print(f"[done] wrote {args.out}  ({total_dets} total detections in GLOBAL frame)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
