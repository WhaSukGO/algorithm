#!/usr/bin/env python
"""M-006 Step 1 — download Replica office_0 into the sandbox.

CLAUDE.md Trap #2: MonoGS does NOT consume the raw `.glb` Replica scenes. It
consumes the NICE-SLAM-prepared Replica release, which ships per-frame RGB
(`results/frameXXXXXX.jpg`), depth (`depthXXXXXX.png`), and a ground-truth
trajectory (`traj.txt`, 4x4 row-major poses). This is exactly the layout
MonoGS's `configs/mono/replica/office0.yaml` expects, so we mirror it verbatim.

Source: the canonical NICE-SLAM Replica mirror (same archive MonoGS's own
`scripts/download_replica.sh` pulls). The archive is monolithic (~14 GB, all 8
scenes); we stream it and extract ONLY `office0/` to respect the sandbox disk
budget and the "single scene" mission scope.

Idempotent: if the target already has the expected frame count it skips the
download. No measurement happens here — this only stages read-only input data.
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

REPLICA_URL = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"
# Members we keep — only the office0 scene subtree.
KEEP_PREFIX = "Replica/office0/"
EXPECTED_MIN_FRAMES = 1900  # office0 has 2000 RGB frames; allow slack for naming.


def _extracted_frame_count(scene_dir: Path) -> int:
    results = scene_dir / "results"
    if not results.is_dir():
        return 0
    return len(list(results.glob("frame*.jpg")))


def _zip_is_complete(zip_path: Path) -> bool:
    """True iff zip_path exists and has a valid End-of-Central-Directory record.

    CLAUDE.md Trap #6: a download interrupted mid-stream leaves a file that
    *exists* but whose central directory (written last) is missing, so
    ``zipfile.is_zipfile`` returns False. This lets us tell a complete cache
    from a truncated one — the bare ``.exists()`` check could not, and would
    blindly "reuse" a corrupt archive and then crash on extraction.
    """
    return zip_path.is_file() and zipfile.is_zipfile(zip_path)


def download(dest_root: Path, url: str = REPLICA_URL) -> Path:
    """Stream Replica.zip and extract only the office0 subtree under dest_root."""
    scene_dir = dest_root / "office0"
    have = _extracted_frame_count(scene_dir)
    if have >= EXPECTED_MIN_FRAMES:
        print(f"[download_replica] office0 already present ({have} frames) — skip")
        return scene_dir

    dest_root.mkdir(parents=True, exist_ok=True)
    zip_path = dest_root / "Replica.zip"
    part_path = dest_root / "Replica.zip.part"

    # Trap #6: a prior interrupted run can leave a truncated Replica.zip that
    # exists but is unreadable. Treat only a *complete* (valid EOCD) archive as
    # a usable cache; otherwise discard and re-download so the stage self-heals.
    if zip_path.exists() and not _zip_is_complete(zip_path):
        print(f"[download_replica] cached {zip_path} is truncated/corrupt — re-downloading")
        zip_path.unlink()
    if part_path.exists():
        part_path.unlink()  # never resume a stale partial; always start clean

    if not zip_path.exists():
        print(f"[download_replica] streaming {url} -> {zip_path}")
        with urlopen(url) as resp, open(part_path, "wb") as out:
            chunk = 1 << 20  # 1 MiB
            read = 0
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                read += len(buf)
                if read % (256 << 20) < chunk:  # log every ~256 MiB
                    print(f"[download_replica]   {read / (1 << 30):.1f} GiB")
        # Atomic publish: validate the freshly-streamed archive, then rename it
        # into place in one step so the mere existence of Replica.zip implies a
        # complete download (closing the Trap #6 window for the next run).
        if not _zip_is_complete(part_path):
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                "downloaded archive failed zip validation (stream truncated?); "
                "no Replica.zip published — re-run to retry."
            )
        os.replace(part_path, zip_path)
    else:
        print(f"[download_replica] reusing cached {zip_path}")

    print(f"[download_replica] extracting members under '{KEEP_PREFIX}'")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.startswith(KEEP_PREFIX)]
        if not members:
            raise RuntimeError(
                f"archive contained no members under {KEEP_PREFIX!r}; "
                "the upstream layout may have changed — re-verify the mirror."
            )
        # Flatten 'Replica/office0/...' -> 'office0/...' under dest_root.
        for m in members:
            rel = m[len("Replica/"):]
            target = dest_root / rel
            if m.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as fsrc, open(target, "wb") as fdst:
                fdst.write(fsrc.read())

    got = _extracted_frame_count(scene_dir)
    if got < EXPECTED_MIN_FRAMES:
        raise RuntimeError(
            f"extracted only {got} frames (< {EXPECTED_MIN_FRAMES}); "
            "extraction incomplete — do NOT proceed to MonoGS run."
        )
    print(f"[download_replica] office0 ready: {got} frames at {scene_dir}")
    return scene_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download Replica office0 for M-006.")
    ap.add_argument(
        "--dest",
        default="runs/data",
        help="destination root (default: runs/data, relative to /workspace)",
    )
    ap.add_argument("--url", default=REPLICA_URL, help="Replica.zip mirror URL")
    args = ap.parse_args(argv)
    download(Path(args.dest), args.url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
