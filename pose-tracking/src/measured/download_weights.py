"""Download CenterPoint pretrained checkpoint + SHA-256 verify.

Checkpoint: centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus
Source:     OpenMMLab model zoo (https://github.com/open-mmlab/mmdetection3d).

Run inside container:
    python algorithm/pose-tracking/src/measured/download_weights.py --out /weights
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

CKPT_FILENAME = (
    "centerpoint_02pillar_second_secfpn_circlenms_4x8_cyclic_20e_nus"
    "_20220810_030004-9061688e.pth"
)
CKPT_URL = (
    "https://download.openmmlab.com/mmdetection3d/v1.1.0_models/centerpoint/"
    + CKPT_FILENAME
)
# Lock once on first successful download; subsequent runs verify against it.
EXPECTED_SHA256 = None  # filled in by first run; commit to git after lock.


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] GET {url}")
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("content-length", "0"))
        seen = 0
        chunk = 1 << 20
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            out.write(buf)
            seen += len(buf)
            if total:
                pct = 100.0 * seen / total
                print(f"\r[download] {seen / 1e6:8.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)
    print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch CenterPoint pretrained ckpt.")
    p.add_argument("--out", type=Path, required=True, help="Target dir (e.g. /weights)")
    args = p.parse_args(argv)

    dest = args.out / CKPT_FILENAME
    if dest.exists():
        print(f"[skip] {dest} already present")
    else:
        download(CKPT_URL, dest)

    sha = sha256_of(dest)
    print(f"[sha256] {sha}  {dest.name}")
    if EXPECTED_SHA256 and sha != EXPECTED_SHA256:
        print(f"ERROR: SHA mismatch.  Expected {EXPECTED_SHA256}, got {sha}.", file=sys.stderr)
        return 2

    # Record lock-candidate next to the ckpt for human review.
    (args.out / f"{CKPT_FILENAME}.sha256").write_text(sha + "\n")
    print("[done] CenterPoint ckpt ready at", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
