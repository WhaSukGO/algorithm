#!/usr/bin/env python3
"""fetch_images.py - acquire the MegaDepth-1500 test images (code_plan Step 1).

This is the DEFERRED, turn-free image download (see CLAUDE.md "MegaDepth-1500
data sources" + [[feedback-acquisition-turn-free]]). It runs DETACHED inside the
mission container (pip + network confirmed there) via ``fetch_images.cmd``, so it
costs zero research turns: ``mission.ps1`` only polls the sentinel this script
writes LAST.

WHAT IT FETCHES (apples-to-apples correct)
------------------------------------------
The canonical LoFTR ``megadepth_test_1500.tar`` (Google-Drive file id
``12yKniNWebDHRTCwhBNJmxYMPgqYX3Nhv``, ~597 MB) -- the D2-Net Undistorted_SfM
frames for scenes 0015 + 0022 that the npz ``intrinsics`` were calibrated on.
These are the EXACT images the GT poses/intrinsics belong to, so the cv2-RANSAC
baseline and the lab estimator both read geometry-consistent pixels (no
MegaDepth_v1 undistortion drift). A plain ``curl`` hits Drive's >100 MB
virus-scan interstitial, so ``gdown`` (handles the confirm token) is used; it is
pip-installed at runtime because env IS baseline and a one-off download helper is
invisible plumbing, not a mission dependency.

INTEGRITY (the M-009 poisoned-cache lesson)
-------------------------------------------
"Done" is never name-based. After download the tar is opened + member-walked
(``tarfile.getmembers`` forces a full header read -> a truncated tar raises), and
the REAL gate is that all 47 distinct images referenced by the 25 tiny pairs
extract and resolve on disk. Only then is ``images_done.flag`` written, and it
carries STATUS=OK/FAIL so the resume turn (blocked -> executing) reads the outcome
instead of guessing. The flag is written LAST in every terminal path so the
cmd-exist ``done_check`` can never fire on a half-finished extract.

ASCII-only stdout (cp949 host console, M-009). Deterministic. Single process.
"""
from __future__ import annotations

import subprocess
import sys
import tarfile
import traceback
from pathlib import Path

# --- canonical source (pinned 2026-05-31; verified live: name + 597M size) -----
GDRIVE_FILE_ID = "12yKniNWebDHRTCwhBNJmxYMPgqYX3Nhv"  # megadepth_test_1500.tar
TAR_NAME = "megadepth_test_1500.tar"

WORKSPACE = Path("/workspace")
DATA_DIR = WORKSPACE / "runs" / "data" / "megadepth"
SCENE_INFO = DATA_DIR / "scene_info"
IMAGES_ROOT = DATA_DIR / "images"
DL_DIR = DATA_DIR / "_download"
TAR_PATH = DL_DIR / TAR_NAME
FLAG = DATA_DIR / "images_done.flag"

TINY_LIMIT = 25  # the tiny-first validation set; its 47 distinct images gate "done"


def _write_flag(status: str, **fields) -> None:
    """Write the done_check sentinel LAST, carrying the outcome for the resume turn."""
    FLAG.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"STATUS={status}"]
    lines += [f"{k}={v}" for k, v in fields.items()]
    FLAG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[fetch_images] wrote sentinel {FLAG} STATUS={status}")


def _ensure_gdown():
    try:
        import gdown  # noqa: F401
        return __import__("gdown")
    except Exception:
        print("[fetch_images] installing gdown (one-off download helper)...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "gdown"],
            check=True,
        )
        import gdown  # noqa: F401
        return __import__("gdown")


def _tar_ok(path: Path) -> bool:
    """True iff ``path`` is a fully-readable tar (forces a header walk)."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with tarfile.open(path) as tf:
            tf.getmembers()
        return True
    except (tarfile.TarError, OSError):
        return False


def _download_tar(gdown) -> None:
    """Fetch the tar via gdown unless a valid one is already cached (idempotent)."""
    DL_DIR.mkdir(parents=True, exist_ok=True)
    if _tar_ok(TAR_PATH):
        print(f"[fetch_images] cache OK: {TAR_PATH.name} ({TAR_PATH.stat().st_size} B)")
        return
    if TAR_PATH.exists():
        print("[fetch_images] cached tar failed verify -> re-downloading from zero")
        TAR_PATH.unlink()
    print(f"[fetch_images] gdown {TAR_NAME} (id={GDRIVE_FILE_ID}) -> {TAR_PATH}")
    try:
        gdown.download(id=GDRIVE_FILE_ID, output=str(TAR_PATH), quiet=False, resume=True)
    except TypeError:
        # older gdown lacks resume=/id= kwargs
        gdown.download(
            url=f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}",
            output=str(TAR_PATH), quiet=False,
        )
    if not _tar_ok(TAR_PATH):
        raise RuntimeError("downloaded tar failed integrity check (truncated/corrupt)")


def _safe_extract(tar_path: Path, dest: Path) -> int:
    """Extract, rewriting member paths so ``Undistorted_SfM/...`` sits at ``dest``
    root (the layout the npz image_paths expect -> direct resolve, no rglob scan).

    Skips absolute / parent-escaping members (tar traversal guard).
    Returns the number of regular files written.
    """
    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
        # Strip any prefix before the first "Undistorted_SfM" component so the
        # on-disk path matches the npz image_path exactly.
        for m in members:
            name = m.name.replace("\\", "/").lstrip("./")
            parts = name.split("/")
            if "Undistorted_SfM" in parts:
                name = "/".join(parts[parts.index("Undistorted_SfM"):])
            if not name or name.startswith("/") or ".." in name.split("/"):
                continue
            target = (dest / name).resolve()
            if dest.resolve() not in target.parents and target != dest.resolve():
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with open(target, "wb") as out:
                out.write(src.read())
            written += 1
    print(f"[fetch_images] extracted {written} files -> {dest}")
    return written


def _verify_tiny_images() -> tuple[int, int]:
    """Gate: every distinct image of the 25 tiny pairs must resolve on disk."""
    sys.path.insert(0, str(WORKSPACE / "src"))
    from data.megadepth import load_pairs, resolve_image  # noqa: E402

    pairs = load_pairs(SCENE_INFO, limit=TINY_LIMIT)
    wanted = set()
    for p in pairs:
        wanted.add(p.image_path0)
        wanted.add(p.image_path1)
    found = sum(1 for ip in wanted if resolve_image(IMAGES_ROOT, ip) is not None)
    print(f"[fetch_images] tiny images resolved {found}/{len(wanted)}")
    return found, len(wanted)


def main() -> int:
    print("[fetch_images] START (detached, net-only, single-process)")
    try:
        gdown = _ensure_gdown()
        _download_tar(gdown)
        n_files = _safe_extract(TAR_PATH, IMAGES_ROOT)
        found, total = _verify_tiny_images()
        if found != total:
            _write_flag("FAIL", reason="tiny_images_incomplete",
                        tiny=f"{found}/{total}", extracted=n_files)
            return 1
        _write_flag("OK", tiny=f"{found}/{total}", extracted=n_files,
                    tar_bytes=TAR_PATH.stat().st_size)
        print("[fetch_images] DONE OK")
        return 0
    except Exception as exc:  # noqa: BLE001 - sentinel must always be written
        print("[fetch_images] ERROR:", exc)
        traceback.print_exc()
        _write_flag("FAIL", reason=str(exc).replace("\n", " ")[:200])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
