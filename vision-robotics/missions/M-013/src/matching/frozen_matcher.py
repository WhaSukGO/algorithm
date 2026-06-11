#!/usr/bin/env python3
"""frozen_matcher.py -- frozen SuperPoint + LightGlue correspondences (Step 2).

THE INTEGRITY HINGE OF THE MISSION. This module runs the FROZEN pretrained
SuperPoint+LightGlue matcher (cvg/LightGlue, pinned commit) ONCE per pair and
caches the resulting correspondences to disk. BOTH the external cv2-RANSAC
baseline AND the lab differentiable estimator then read those IDENTICAL cached
matches -- never re-matching, never tuning the matcher per method. The matcher
is the fixed front-end; the only thing that varies downstream is the pose
solver. If this caching were skipped (each method re-running the matcher), the
comparison would not be apples-to-apples and the mission would be worthless.

WHAT IS FROZEN (hard rule, see CLAUDE.md)
-----------------------------------------
SuperPoint (keypoints + descriptors) and LightGlue (learned matching) are
loaded with their pretrained weights, put in ``.eval()`` mode, and run under
``torch.no_grad()``. They are NEVER fine-tuned. ``max_num_keypoints`` and the
LightGlue config are pinned constants so "pair k" yields the same matches on
every run -- the determinism the v3-C oracle demands.

NO RESIZE (apples-to-apples with the npz intrinsics)
----------------------------------------------------
The MegaDepth-1500 ``scene_info`` intrinsics K are calibrated at the native
Undistorted_SfM image resolution. We therefore load images at native
resolution and do NOT resize, so the SuperPoint keypoint pixel coordinates and
the npz K refer to the SAME image plane. Both the baseline and ours normalise
those pixels by the SAME K downstream, so any internal-consistency holds
regardless of absolute scale. (The LightGlue paper resizes to longer-side 1600
and rescales K; we keep native res because it removes one transform and keeps
the pixel<->K correspondence trivially exact for this comparison.)

SINGLE-PROCESS GPU (host wall, see [[host_wsl2_no_cuda_ipc]])
------------------------------------------------------------
Extractor and matcher live in ONE process on ONE CUDA device. No
``torch.multiprocessing.spawn``, no CUDA-IPC tensor sharing. This is plain
single-process inference -- host-safe by construction.

CACHE FORMAT (runs/matches/pair_{index:05d}.npz)
------------------------------------------------
Per pair, a self-contained npz carrying everything a downstream solver needs so
it never has to re-touch images or the loader:
    pts0      float32 (M,2)  matched keypoints in image0 pixels
    pts1      float32 (M,2)  matched keypoints in image1 pixels (row-aligned)
    scores    float32 (M,)   LightGlue matching confidence
    K0,K1     float64 (3,3)  intrinsics (from the npz, unchanged)
    T_0to1    float64 (4,4)  GT relative pose cam0->cam1 (for the AUC oracle)
    index, scene, image_path0/1, n_matches  (metadata)
A ``manifest.json`` lists every cached pair so the oracle can iterate the FIXED
set deterministically.

ASCII-only stdout (cp949 host console, M-009 PYTHONUTF8 trap).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make the sibling data loader importable whether run as a script or a module.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from data import megadepth  # noqa: E402

# Pinned matcher config (frozen -- do NOT tune per method).
MAX_KEYPOINTS = 2048
LIGHTGLUE_FEATURES = "superpoint"


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_matcher(device: str):
    """Construct the FROZEN extractor + matcher in eval mode on ``device``."""
    import torch
    from lightglue import LightGlue, SuperPoint

    # Determinism for a fixed-weight inference front-end (v3-C oracle needs
    # byte-stable matches): eval mode + no cudnn autotune + fixed seed.
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
    matcher = LightGlue(features=LIGHTGLUE_FEATURES).eval().to(device)
    return extractor, matcher


def _load_image(path: Path, device: str):
    """Load an image to a CxHxW float tensor in [0,1] at NATIVE resolution."""
    from lightglue.utils import load_image
    return load_image(str(path)).to(device)  # no resize -> matches npz K


def match_pair(extractor, matcher, img_path0: Path, img_path1: Path, device: str):
    """Run frozen SP+LG on one pair -> (pts0, pts1, scores) as numpy arrays."""
    import numpy as np
    import torch
    from lightglue.utils import rbd

    with torch.no_grad():
        im0 = _load_image(img_path0, device)
        im1 = _load_image(img_path1, device)
        f0 = extractor.extract(im0)
        f1 = extractor.extract(im1)
        out = matcher({"image0": f0, "image1": f1})
        f0, f1, out = (rbd(x) for x in (f0, f1, out))
        kpts0, kpts1 = f0["keypoints"], f1["keypoints"]
        matches = out["matches"]            # (M,2) indices into kpts0/kpts1
        scores = out.get("scores", None)    # (M,) matching confidence
        m0 = kpts0[matches[:, 0]]
        m1 = kpts1[matches[:, 1]]
        pts0 = m0.detach().cpu().numpy().astype(np.float32)
        pts1 = m1.detach().cpu().numpy().astype(np.float32)
        if scores is not None:
            sc = scores.detach().cpu().numpy().astype(np.float32)
        else:
            sc = np.ones((pts0.shape[0],), dtype=np.float32)
    return pts0, pts1, sc


def run(info_dir: Path, images_root: Path, out_dir: Path, limit: int | None):
    """Match the FIXED tiny/full pair list and cache each pair's matches."""
    import numpy as np

    pairs = megadepth.load_pairs(info_dir, limit=limit)
    device = _device()
    extractor, matcher = build_matcher(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "device": device,
        "max_keypoints": MAX_KEYPOINTS,
        "lightglue_features": LIGHTGLUE_FEATURES,
        "n_pairs": len(pairs),
        "pairs": [],
        "all_images_resolved": True,
    }
    for p in pairs:
        f0 = megadepth.resolve_image(images_root, p.image_path0)
        f1 = megadepth.resolve_image(images_root, p.image_path1)
        if f0 is None or f1 is None:
            manifest["all_images_resolved"] = False
            manifest["pairs"].append({
                "index": p.index, "scene": p.scene, "resolved": False,
                "image_path0": p.image_path0, "image_path1": p.image_path1,
            })
            continue
        pts0, pts1, sc = match_pair(extractor, matcher, f0, f1, device)
        cache = out_dir / f"pair_{p.index:05d}.npz"
        np.savez(
            cache,
            pts0=pts0, pts1=pts1, scores=sc,
            K0=p.K0, K1=p.K1, T_0to1=p.T_0to1,
            index=np.int64(p.index), scene=p.scene,
            image_path0=p.image_path0, image_path1=p.image_path1,
            n_matches=np.int64(pts0.shape[0]),
        )
        manifest["pairs"].append({
            "index": p.index, "scene": p.scene, "resolved": True,
            "n_matches": int(pts0.shape[0]),
            "cache": cache.name,
        })

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parents[2]  # M-011/
    dd = base / "runs" / "data" / "megadepth"
    ap = argparse.ArgumentParser(
        description="Frozen SuperPoint+LightGlue -> cached correspondences "
                    "(identical matches for baseline and ours).")
    ap.add_argument("--info-dir", default=str(dd / "scene_info"))
    ap.add_argument("--images-root", default=str(dd / "images"))
    ap.add_argument("--out-dir", default=str(base / "runs" / "matches"))
    ap.add_argument("-n", "--limit", type=int, default=None,
                    help="first N pairs (deterministic). Default: all 1500")
    ap.add_argument("--tiny", action="store_true", help="shortcut for --limit 25")
    ap.add_argument("--json", action="store_true", help="emit the manifest as JSON")
    args = ap.parse_args(argv)

    limit = 25 if args.tiny else args.limit
    manifest = run(Path(args.info_dir), Path(args.images_root),
                   Path(args.out_dir), limit)

    resolved = [p for p in manifest["pairs"] if p.get("resolved")]
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(f"[matcher] device={manifest['device']} "
              f"kpts<={manifest['max_keypoints']} feats={manifest['lightglue_features']}")
        for r in resolved[:10]:
            print(f"  [{r['index']:>4}] {r['scene']} matches={r['n_matches']} "
                  f"-> {r['cache']}")
        if len(resolved) > 10:
            print(f"  ... (+{len(resolved) - 10} more)")
        print(f"[matcher] cached {len(resolved)}/{manifest['n_pairs']} pairs "
              f"all_images_resolved={manifest['all_images_resolved']}")
    # Fail if any pair could not resolve its images -- the fixed set must be
    # complete or the baseline-vs-ours comparison would silently drop pairs.
    ok = manifest["all_images_resolved"] and len(resolved) == manifest["n_pairs"]
    print(f"[matcher] MATCH {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
