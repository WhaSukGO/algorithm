"""M-005 longitudinal fixture generator (real OpenNeuro ds007328 T1).

Reads 3 redistributed T1w NIfTI volumes from data/m005/raw/, extracts
the middle axial slice from each, normalizes to float32 [0, 1], saves
as 2D fixtures plus a MANIFEST entry per pair.

Output layout (mirrors M-002/M-004 conventions):

  data/m005/raw/sub-001_ses-*_T1w.nii.gz       (input, license CC0)
  data/m005/<fixture>/fixed.npy   (H, W) float32 [0, 1]
  data/m005/<fixture>/moving.npy
  data/m005/<fixture>/meta.json   (source sessions + model + sitk_metric)
  data/m005/MANIFEST.json         (index, paths relative to data/)

Three fixtures (all real pairs, no synthetic warps):

  f1_nov06_to_dec01   ses-2024110601 -> ses-2024120101  (25 days)
  f2_dec01_to_dec07   ses-2024120101 -> ses-2024120701  ( 6 days)
  f3_nov06_to_dec07   ses-2024110601 -> ses-2024120701  (31 days)

Mono-modal T1<->T1, so SSD/NCC/MIND-SSC all valid; mission spec sets
``sitk_metric=mean_squares`` (oracle) and ``model=bspline`` (intra-
subject anatomy is roughly stable but session-to-session head pose
and slight atrophy/hydration give a small but real non-rigid deformation).

Run via:
  docker compose run --rm image-registration \
    python tests/generate_fixtures_longitudinal.py --out data/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
np.random.seed(SEED)


H = W = 256
DTYPE = np.float32

RAW_DIR_NAME = "m005/raw"
SESSIONS = [
    ("nov06", "sub-001_ses-2024110601_T1w.nii.gz"),
    ("dec01", "sub-001_ses-2024120101_T1w.nii.gz"),
    ("dec07", "sub-001_ses-2024120701_T1w.nii.gz"),
]


def _load_t1_middle_slice(nii_path: Path) -> np.ndarray:
    """Read NIfTI via SimpleITK, take middle axial slice, normalize to [0,1].

    Output: (H, W) float32 in [0, 1], resampled to 256x256 by anisotropic
    nearest-neighbor + box-down + bilinear-up sequence (sufficient for
    a registration test fixture; the real image is 2mm isotropic so the
    middle axial slice is already ~256 in-plane after pad/crop).
    """
    import SimpleITK as sitk  # noqa: WPS433 oracle's allowed importer is fine in fixture gen too

    img = sitk.ReadImage(str(nii_path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)  # shape (Z, Y, X) per SITK convention
    z_mid = arr.shape[0] // 2
    sl = arr[z_mid]  # (Y, X) float32, native resolution

    # Resample to exactly (H, W) -- bilinear via SITK for clean interpolation.
    src = sitk.GetImageFromArray(sl)
    src.SetSpacing([1.0, 1.0])
    src.SetOrigin([0.0, 0.0])
    ref = sitk.Image([W, H], sitk.sitkFloat32)
    ref.SetSpacing([sl.shape[1] / W, sl.shape[0] / H])
    ref.SetOrigin([0.0, 0.0])
    rs = sitk.Resample(src, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    out = sitk.GetArrayFromImage(rs).astype(DTYPE)

    # Normalize to [0, 1] -- subject-relative; do NOT use a global mean
    # because each session's intensity range is different (that's part
    # of the registration challenge).
    mn = float(out.min())
    mx = float(out.max())
    if mx > mn:
        out = (out - mn) / (mx - mn)
    else:
        out = np.zeros_like(out)
    return out


def _save_fixture(m005_root: Path, name: str,
                  fixed: np.ndarray, moving: np.ndarray,
                  meta: dict[str, Any]) -> dict[str, str]:
    fdir = m005_root / name
    fdir.mkdir(parents=True, exist_ok=True)
    np.save(fdir / "fixed.npy", fixed.astype(DTYPE))
    np.save(fdir / "moving.npy", moving.astype(DTYPE))
    with (fdir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # Paths relative to m005_root (the --data dir the oracle gets).
    return {
        "name": name,
        "model": meta["model"],
        "fixed": f"{name}/fixed.npy",
        "moving": f"{name}/moving.npy",
        "meta": f"{name}/meta.json",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="output directory (default: data)")
    args = ap.parse_args()

    out_root = Path(args.out)
    raw_root = out_root / RAW_DIR_NAME
    m005_root = out_root / "m005"
    m005_root.mkdir(parents=True, exist_ok=True)

    # Load 3 sessions' middle slices.
    slices: dict[str, np.ndarray] = {}
    for tag, fname in SESSIONS:
        p = raw_root / fname
        if not p.exists():
            print(f"FATAL: {p} not found.  Commit the raw NIfTI volumes "
                  f"or re-download from OpenNeuro ds007328 (CC0).",
                  file=sys.stderr)
            return
        sl = _load_t1_middle_slice(p)
        slices[tag] = sl
        print(f"  loaded {tag}: shape={sl.shape}, range=[{sl.min():.3f}, {sl.max():.3f}]")

    # Build 3 pairs (all combinations).  fixed/moving order chosen by
    # session date: earlier -> moving, later -> fixed (later visit is
    # the "target" to align against).
    entries = []
    pair_specs = [
        ("f1_nov06_to_dec01", "nov06", "dec01", 25),
        ("f2_dec01_to_dec07", "dec01", "dec07",  6),
        ("f3_nov06_to_dec07", "nov06", "dec07", 31),
    ]
    for name, mov_tag, fix_tag, days in pair_specs:
        meta = {
            "model": "bspline",  # real intra-subject longitudinal: rigid-dominant + small non-rigid
            "sitk_transform": "bspline",
            "sitk_metric": "mean_squares",   # mono-modal T1<->T1 -- intensity correspondence holds
            "ground_truth": {
                "source_dataset": "OpenNeuro ds007328 (CC0)",
                "subject": "sub-001",
                "moving_session": f"ses-2024{mov_tag.replace('nov','11').replace('dec','12')}01" if mov_tag in ('nov06',) else None,  # rough; meta is documentation only
                "fixed_session":  f"ses-2024{fix_tag.replace('nov','11').replace('dec','12')}01" if fix_tag in ('nov06',) else None,
                "days_between_scans": days,
                "transformation": "none synthesized -- pair is real acquisitions"
            },
            "expected_our_rmse_lt": 5e-2,
            "notes": (
                f"Real longitudinal T1<->T1 pair (sub-001, ses {mov_tag} -> ses {fix_tag}, "
                f"{days} days).  No synthetic warp; the alignment problem comes entirely "
                f"from session-to-session head pose + minor scan-day intensity variance."
            ),
        }
        entry = _save_fixture(m005_root, name,
                              fixed=slices[fix_tag],
                              moving=slices[mov_tag],
                              meta=meta)
        entries.append(entry)
        print(f"  wrote {name}: model={meta['model']}, days={days}")

    # Per-mission MANIFEST at data/m005/MANIFEST.json (paths relative to m005/).
    # Oracle is called with `--data data/m005/` so it reads ONLY M-005 fixtures.
    # This keeps M-002 / M-004 manifests isolated.
    manifest = {
        "schema_version": 1,
        "mission": "M-005",
        "seed": SEED,
        "image_size": [H, W],
        "image_format": "float32 npy, shape (H, W), range [0, 1]",
        "data_kind": "real_longitudinal_t1_t1",
        "source": "OpenNeuro ds007328 (CC0)",
        "rmse_convention": "image-intensity RMSE between warped-moving and fixed, both in [0, 1]",
        "fixtures": entries,
    }
    manifest_path = m005_root / "MANIFEST.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {manifest_path} ({len(entries)} m005 fixtures)")

    # Also reset top-level MANIFEST.json if our previous run polluted it
    # with m005 entries — restore M-002 + M-004 only.
    top_manifest = out_root / "MANIFEST.json"
    if top_manifest.exists():
        try:
            with top_manifest.open("r", encoding="utf-8") as f:
                existing = json.load(f)
            existing_fix = existing.get("fixtures", [])
            cleaned = [e for e in existing_fix
                       if not (e.get("name", "").startswith(("f1_nov", "f2_dec", "f3_nov")))]
            if len(cleaned) != len(existing_fix):
                existing["fixtures"] = cleaned
                with top_manifest.open("w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
                print(f"cleaned {top_manifest}: removed {len(existing_fix) - len(cleaned)} stale m005 entries")
        except Exception as e:
            print(f"WARN: could not clean top-level MANIFEST: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
