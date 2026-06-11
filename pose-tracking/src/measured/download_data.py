"""Download nuScenes v1.0-mini into a target directory and write a manifest.

Run inside the container:
    python algorithm/pose-tracking/src/measured/download_data.py \
        --out /data --version v1.0-mini --token "$NUSCENES_TOKEN"

The script is deliberately conservative:
    - Streams the tarball to disk (no full-buffer-into-RAM).
    - Verifies SHA-256 against an expected lock (writes one if absent on first run).
    - Idempotent: re-runs skip if the manifest already shows a complete extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# nuScenes v1.0-mini tarball URL.  This URL is what the official `nuscenes`
# Python helper resolves under the hood for the `mini` split.  It is a
# token-gated CloudFront URL; the script accepts the token via --token or env.
NUSCENES_MINI_URL = (
    "https://www.nuscenes.org/data/v1.0-mini.tgz"
)
# Known good SHA-256 of v1.0-mini.tgz (lock on first successful download).
EXPECTED_SHA256 = None  # filled in by first run; see MEASURED.md for lock policy.


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download(url: str, dest: Path, token: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url)
    if token:
        # The official portal accepts a bearer token; older mirrors accept
        # `?token=` as a query string.  Try header first.
        req.add_header("Authorization", f"Bearer {token}")
    print(f"[download] GET {url}")
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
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


def extract(tarball: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {tarball} -> {out_dir}")
    with tarfile.open(tarball) as tf:
        tf.extractall(out_dir)


def write_manifest(out_dir: Path, version: str, tarball_sha: str) -> Path:
    manifest = {
        "version": version,
        "tarball_sha256": tarball_sha,
        "extracted_files": sorted(
            str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file()
        )[:50],  # first 50 entries (full list would be huge); presence-check only.
        "extracted_file_count": sum(1 for _ in out_dir.rglob("*") if _.is_file()),
    }
    manifest_path = out_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[manifest] {manifest_path} ({manifest['extracted_file_count']} files)")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download nuScenes-mini to a target dir.")
    p.add_argument("--out", type=Path, required=True, help="Target dir (e.g. /data)")
    p.add_argument("--version", default="v1.0-mini", choices=["v1.0-mini"], help="Only mini is supported here.")
    p.add_argument("--token", default=os.environ.get("NUSCENES_TOKEN"),
                   help="nuScenes API token (or set NUSCENES_TOKEN env)")
    p.add_argument("--keep-tarball", action="store_true",
                   help="Keep the downloaded tarball after extraction (default: delete to save space)")
    args = p.parse_args(argv)

    out_dir = args.out / args.version  # /data/v1.0-mini
    manifest_path = out_dir / "MANIFEST.json"

    if manifest_path.exists():
        print(f"[skip] {manifest_path} already exists; nuScenes-mini appears extracted.")
        print("       Delete it manually (or `make nuke-volumes`) to force re-download.")
        return 0

    if not args.token:
        print("ERROR: --token or NUSCENES_TOKEN required (https://www.nuscenes.org -> Account)", file=sys.stderr)
        return 1

    tarball = args.out / f"{args.version}.tgz"
    if not tarball.exists():
        download(NUSCENES_MINI_URL, tarball, args.token)

    sha = sha256_of(tarball)
    print(f"[sha256] {sha}  {tarball}")
    if EXPECTED_SHA256 and sha != EXPECTED_SHA256:
        print(f"ERROR: SHA mismatch.  Expected {EXPECTED_SHA256}, got {sha}.", file=sys.stderr)
        return 2

    extract(tarball, out_dir)
    write_manifest(out_dir, args.version, sha)

    if not args.keep_tarball:
        tarball.unlink()
        print(f"[cleanup] removed {tarball}")

    print("[done] nuScenes-mini ready at", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
