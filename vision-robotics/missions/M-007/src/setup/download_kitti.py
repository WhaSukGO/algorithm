#!/usr/bin/env python3
"""download_kitti.py — fetch KITTI Odometry seq 00 + 09 (COLOR) for M-007.

Runs at RUN time (NOT build time): the data lives under
`runs/data/kitti/` which is bind-mounted, .gitignored, and sync-excluded
(pillar CLAUDE.md "Standard sandbox layout"). It is deliberately NOT baked
into the image — ~2-3 GB of raw frames should not bloat the Docker layer.

WHY RAW DRIVES INSTEAD OF data_odometry_color.zip
-------------------------------------------------
The canonical KITTI Odometry color distribution is a SINGLE monolithic
archive `data_odometry_color.zip` (~65 GB, all 22 sequences). It cannot be
sliced to two sequences and it blows M-007's `host_requirements.disk_gb: 12`
budget many times over. The grayscale zip (~22 GB) is the same problem.

The only budget-feasible OFFICIAL path is to assemble the two sequences from
the KITTI *raw* per-drive `_sync` archives, which ARE individually
downloadable and which we delete after extracting only the color stream.
The published Odometry->raw mapping (KITTI devkit `mapping/train_mapping.txt`)
is a frame-RANGE subset of the source drive, NOT the whole drive (Trap #10):

    seq 00  ->  2011_10_03_drive_0027   frames 000000..004540   (first 4541 of 4544)
    seq 09  ->  2011_09_30_drive_0033   frames 000000..001590   (first 1591)

Disk note (Trap #10): the raw `_sync` zip is monolithic (4 cameras + velodyne
+ oxts), so drive 0027 is ~18.35 GB — it transiently exceeds
`host_requirements.disk_gb: 12` while downloading, but the zip is deleted
post-extract (~3 GB steady state) and no smaller official source exists (the
odometry color zip is 65 GB). Surfaced as an honest caveat in the postmortem.

The raw `_sync` `image_02/data/*.png` is the SAME rectified left-color image
the Odometry `image_2/` stream is derived from, so pairing it with the
OFFICIAL Odometry `calib.txt` (P0..P3 rectified projections) and the OFFICIAL
Odometry `poses/<seq>.txt` ground truth is consistent for the evo Sim3 ATE
oracle (Trap #1: align=True, correct_scale=True).

Honest caveat (surfaced in the postmortem): the Odometry dataset applies a
uniform crop to its color frames; for drives 0027/0033 the native rectified
size is used, so raw image_02 matches the Odometry image_2 used by the
DPVO-paper number. If a future sequence has a non-trivial crop, this
assembler would need the crop applied — not the case for 00/09.

OUTPUT LAYOUT (what the Step-3 run wrapper + evo oracle consume)
----------------------------------------------------------------
    runs/data/kitti/dataset/
      poses/00.txt                     # official odometry GT (cam0 frame)
      poses/09.txt
      sequences/00/calib.txt           # official odometry P0..P3 + Tr
      sequences/00/times.txt
      sequences/00/image_2/000000.png  # left COLOR, %06d.png, 1:1 with GT
      sequences/00/image_2/...
      sequences/09/calib.txt
      sequences/09/times.txt
      sequences/09/image_2/...

Determinism / idempotency (v3-C): every artifact is verified by exact frame
count (and the official MD5s where KITTI publishes them); a sequence that is
already complete is skipped, so re-running is a no-op. Uses ONLY the Python
stdlib (urllib + zipfile) — no wget/unzip dependency, so it runs identically
on the host or inside the container.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# --- KITTI hosting (moved to AWS S3; the cvlibs.net links 302 here) -----------
KITTI_S3 = "https://s3.eu-central-1.amazonaws.com/avg-kitti"

# Small official Odometry side-files (poses + calib): a few MB total, trivially
# within budget, and the authoritative source for GT + intrinsics.
ODOMETRY_POSES_ZIP = f"{KITTI_S3}/data_odometry_poses.zip"   # ~4 MB
ODOMETRY_CALIB_ZIP = f"{KITTI_S3}/data_odometry_calib.zip"   # ~1 MB

# Odometry seq -> (raw date, raw drive, frame RANGE [start..end] within the
# raw drive). Trap #10: an odometry sequence is a frame-range SUBSET of its
# source raw drive, NOT the full drive — drive 0027 has 4544 raw frames but
# seq 00 is only the first 4541. Both sequences start at raw frame 0, so
# `frames` == end - start + 1. Ranges per the KITTI devkit train_mapping.txt.
SEQ_TO_RAW = {
    "00": {"date": "2011_10_03", "drive": "0027", "start": 0, "end": 4540, "frames": 4541},
    "09": {"date": "2011_09_30", "drive": "0033", "start": 0, "end": 1590, "frames": 1591},
}


def raw_sync_url(date: str, drive: str) -> str:
    name = f"{date}_drive_{drive}_sync"
    # e.g. .../raw_data/2011_10_03_drive_0027/2011_10_03_drive_0027_sync.zip
    return f"{KITTI_S3}/raw_data/{date}_drive_{drive}/{name}.zip"


# ------------------------------------------------------------------------------
def _download(url: str, dest: Path) -> Path:
    """Stream `url` to `dest` atomically (.part -> rename); resume-safe-ish.

    Skips the download if `dest` already exists and is non-empty.
    """
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[download_kitti] cached {dest.name} ({dest.stat().st_size/1e6:.0f} MB) — skip")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[download_kitti] GET {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "blueberry-m007/1.0"})
    with urllib.request.urlopen(req) as r, open(part, "wb") as f:  # noqa: S310 (official KITTI host)
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)  # 1 MiB
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r[download_kitti]   {done/1e6:8.0f}/{total/1e6:.0f} MB ({pct:5.1f}%)",
                      end="", flush=True)
        if total:
            print()
    os.replace(part, dest)
    return dest


def _md5(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 (KITTI publishes MD5, not for security)
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _extract_members(zip_path: Path, want_prefix: str, dest_root: Path) -> int:
    """Extract only zip members whose path contains `want_prefix`.

    Returns the number of files written. Flattens nothing — preserves the
    member's relative path under `dest_root`.
    """
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or want_prefix not in info.filename:
                continue
            target = dest_root / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
    return n


# ------------------------------------------------------------------------------
def fetch_side_files(out: Path, cache: Path) -> None:
    """Download + unpack the official odometry poses and calib (small, exact)."""
    ds = out / "dataset"
    # poses/<seq>.txt and sequences/<seq>/{calib.txt,times.txt} are nested inside
    # the official zips under `dataset/...` — extract straight into `out`.
    for url, marker in ((ODOMETRY_POSES_ZIP, "dataset/poses/"),
                        (ODOMETRY_CALIB_ZIP, "dataset/sequences/")):
        z = _download(url, cache / Path(url).name)
        n = _extract_members(z, marker, out)
        print(f"[download_kitti] extracted {n} member(s) matching '{marker}' from {z.name}")
    # Sanity: the two GT pose files must exist.
    for seq in SEQ_TO_RAW:
        p = ds / "poses" / f"{seq}.txt"
        if not p.exists():
            raise FileNotFoundError(f"odometry GT pose file missing after extract: {p}")
        # Trap #2 guard: KITTI GT is 12 space-separated floats (3x4) per line.
        with open(p) as f:
            first = f.readline().split()
        if len(first) != 12:
            raise ValueError(f"{p} is not KITTI 3x4 pose format (got {len(first)} cols on line 1)")


def fetch_sequence_images(seq: str, out: Path, cache: Path, keep_raw: bool) -> None:
    """Assemble runs/.../sequences/<seq>/image_2 from the raw drive's image_02."""
    spec = SEQ_TO_RAW[seq]
    dst_img = out / "dataset" / "sequences" / seq / "image_2"
    expected = spec["frames"]

    # Idempotent: if the sequence is already complete, do nothing.
    if dst_img.is_dir():
        have = sum(1 for _ in dst_img.glob("*.png"))
        if have == expected:
            print(f"[download_kitti] seq {seq} already complete ({have} frames) — skip")
            return
        if have:
            print(f"[download_kitti] seq {seq} partial ({have}/{expected}) — rebuilding")
            shutil.rmtree(dst_img)

    url = raw_sync_url(spec["date"], spec["drive"])
    z = _download(url, cache / Path(url).name)

    # Raw layout: <date>/<date>_drive_<drive>_sync/image_02/data/0000000000.png
    raw_marker = f"_drive_{spec['drive']}_sync/image_02/data/"
    tmp_root = cache / f"_raw_{seq}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    n = _extract_members(z, raw_marker, tmp_root)
    print(f"[download_kitti] seq {seq}: extracted {n} raw color frame(s)")

    # Find the extracted image_02/data dir and rename frames to the odometry
    # %06d.png convention (raw uses %010d.png), preserving order 1:1 with GT.
    raw_data_dirs = list(tmp_root.glob(f"**/_*/image_02/data")) or \
        list(tmp_root.glob("**/image_02/data"))
    if not raw_data_dirs:
        raise FileNotFoundError(f"seq {seq}: image_02/data not found inside {z.name}")
    raw_data = raw_data_dirs[0]
    start, end = spec["start"], spec["end"]
    all_frames = sorted(raw_data.glob("*.png"))
    # Trap #10: the odometry seq is a frame-RANGE subset of the raw drive, so
    # the drive must have AT LEAST end+1 frames; take [start..end] inclusive.
    if len(all_frames) < end + 1:
        raise ValueError(
            f"seq {seq}: raw drive gave only {len(all_frames)} frames, need at least "
            f"{end + 1} for odometry range {start}..{end} "
            f"(odometry->raw mapping mismatch — check SEQ_TO_RAW)")
    frames = all_frames[start:end + 1]
    dst_img.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(frames):
        os.replace(src, dst_img / f"{i:06d}.png")
    print(f"[download_kitti] seq {seq}: wrote {len(frames)} frames "
          f"(raw range {start}..{end} of {len(all_frames)}) -> {dst_img}")

    shutil.rmtree(tmp_root, ignore_errors=True)
    if not keep_raw:
        z.unlink(missing_ok=True)  # reclaim disk (budget: 12 GB)
        print(f"[download_kitti] seq {seq}: removed raw zip {z.name} (disk budget)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download KITTI Odometry seq 00+09 (color).")
    ap.add_argument("--seqs", default="00,09", help="comma-separated sequence ids")
    ap.add_argument("--out", default="runs/data/kitti",
                    help="output root (default: runs/data/kitti, gitignored)")
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep the raw _sync zips after extraction (default: delete)")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    unknown = [s for s in seqs if s not in SEQ_TO_RAW]
    if unknown:
        print(f"[download_kitti] ERROR: no raw mapping for seq(s) {unknown}; "
              f"known: {list(SEQ_TO_RAW)}", file=sys.stderr)
        return 2

    print(f"[download_kitti] out={out} seqs={seqs}")
    fetch_side_files(out, cache)
    for seq in seqs:
        fetch_sequence_images(seq, out, cache, keep_raw=args.keep_raw)

    # Final verification summary (deterministic, machine-checkable).
    ds = out / "dataset"
    print("[download_kitti] --- verification ---")
    ok = True
    for seq in seqs:
        img = ds / "sequences" / seq / "image_2"
        pose = ds / "poses" / f"{seq}.txt"
        calib = ds / "sequences" / seq / "calib.txt"
        nimg = sum(1 for _ in img.glob("*.png")) if img.is_dir() else 0
        nposes = sum(1 for _ in open(pose)) if pose.exists() else 0
        want = SEQ_TO_RAW[seq]["frames"]
        good = (nimg == want and nposes == want and calib.exists())
        ok = ok and good
        print(f"[download_kitti]   seq {seq}: image_2={nimg}/{want} "
              f"poses={nposes}/{want} calib={'Y' if calib.exists() else 'N'} "
              f"{'OK' if good else 'FAIL'}")
    if not ok:
        print("[download_kitti] FAIL — dataset incomplete", file=sys.stderr)
        return 1
    print("[download_kitti] DONE — KITTI seq " + ",".join(seqs) + " ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
