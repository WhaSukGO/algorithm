#!/usr/bin/env python3
"""fetch_scannet.py -- acquire the ScanNet-1500 bundle (code_plan Step 5).

This is the DEFERRED, turn-free data download (see CLAUDE.md "Data acquisition"
+ [[feedback_acquisition_turn_free]]). It is launched DETACHED on the HOST via
fetch_scannet.cmd, so it costs zero research turns: mission.ps1 only polls the
sentinel this script writes LAST (the v3.1 blocked/pending_job path).

WHY HOST, NOT IN-CONTAINER (differs from M-011 fetch_images.py)
--------------------------------------------------------------
M-011 ran its fetch INSIDE the container because it needed ``gdown`` (a Google
Drive confirm-token helper that only lived in the container's pip). Our source
is a plain HTTPS zip on ETH's CVG server -- ``curl`` fetches it directly (no
Drive interstitial), and the integrity layer ``tools/fetch_verified`` lives at
the repo root, which is NOT mounted into the sandbox container (only the sandbox
is, per the greenfield rule). So this script runs on the HOST, where curl,
``tools.fetch_verified`` and the repo tree are all reachable. The gate is
numpy-free (stdlib + ``data.scannet.resolve_image`` only) so no in-container
python is needed to prove the download.

WHAT IT FETCHES (apples-to-apples correct, verified live 2026-06-01)
-------------------------------------------------------------------
The glue-factory / cvg ScanNet1500 bundle:
    https://cvg-data.inf.ethz.ch/scannet/scannet1500.zip   (1090199227 bytes)
Its central directory (read via an HTTP range request before pinning, so the
layout below is GROUND TRUTH, not an assumption) is the RAW-ScanNet layout:

    scannet1500/
      pairs_calibrated.txt                  <- the 1500-pair list (single file)
      sceneXXXX_00/color/<frame>.jpg        <- native-resolution color frames
      sceneXXXX_00/depth/<frame>.png        <- (not needed; skipped on extract)
      sceneXXXX_00/pose/<frame>.txt         <- (not needed; K+T are inline below)
      sceneXXXX_00/intrinsic/*.txt          <- (not needed)

TWO FACTS that correct the Step-4 loader's provisional assumptions, now pinned
by the file itself:

1. ``pairs_calibrated.txt`` is **36 columns**, NOT the 38-col SuperGlue
   pairs-with-gt schema scannet.py provisionally documented. The real schema is:

       path0 path1  K0[9]  K1[9]  T_0to1[16]            (2 + 9 + 9 + 16 = 36)

   i.e. there are NO ``rot0 rot1`` exif-rotation flags. The loader's 38-col
   reader expects ``path0 path1 rot0 rot1 K0[9] K1[9] T[16]`` and documents the
   two rot columns as "0 for ScanNet color". So this fetcher NORMALIZES the
   source into the loader's own documented contract by inserting ``0 0`` after
   the two paths -- a lossless re-expression (the frames are upright, rot=0),
   leaving the verbatim-interface loader UNCHANGED. Output canonical file:
   ``scene_info/scannet_test_1500.txt`` (the name scannet.FULL_PAIRS_TXT
   prefers, so load_pairs finds it directly).

2. K is calibrated for the NATIVE color resolution (~1296x968: fx~1165,
   cx~649, cy~484), NOT 640x480 as the Step-4 docstring guessed. The no-resize
   invariant is PRESERVED regardless: the bundle ships each scene's native-res
   color frames TOGETHER with the K those frames were calibrated for, and the
   frozen matcher consumes both without resizing -- so K and the pixels agree
   and the baseline + ours read identical, geometry-consistent correspondences.
   The absolute resolution is irrelevant to apples-to-apples; only K<->pixels
   consistency matters, and the bundle guarantees it by construction.

INTEGRITY (the M-009 poisoned-cache lesson)
-------------------------------------------
"Done" is never name-based. The zip is fetched through ``tools.fetch_verified``
with ``expect="zip"`` -- which runs ``zipfile.testzip()`` (a full per-member CRC
walk), so a truncated/corrupt archive is caught at download time and the .part
is discarded + re-fetched, never promoted to a poisoned cache. The pinned byte
size is asserted as a second guard. The REAL gate, written into the sentinel, is
that (a) the normalized pair list has exactly 1500 lines of 36 source columns
and (b) every color frame of the 25 tiny pairs resolves on disk via the SAME
``resolve_image`` the matcher/oracle will use. Only then is
``scannet_done.flag`` written, LAST, carrying STATUS=OK/FAIL so the resume turn
reads the outcome instead of guessing. The flag is written LAST in every
terminal path so the cmd-exist done_check can never fire on a half-finished
extract (M-009 .part lesson), yet a hard failure still stops the wait promptly.

ASCII-only stdout (cp949 host console, M-009). Deterministic. Single process.
"""
from __future__ import annotations

import sys
import traceback
import zipfile
from pathlib import Path

# --- canonical source (PINNED; verified live 2026-06-01: HEAD size + range read
#     of the central directory) ---------------------------------------------
ZIP_URL = "https://cvg-data.inf.ethz.ch/scannet/scannet1500.zip"
ZIP_BYTES = 1090199227          # exact Content-Length (2024-01-24 build)
ZIP_TOPDIR = "scannet1500/"     # leading path component to strip on extract
PAIRS_NAME = "pairs_calibrated.txt"

SRC_COLS = 36                   # path0 path1 K0[9] K1[9] T[16]  (NO rot flags)
N_PAIRS_EXPECTED = 1500
TINY_LIMIT = 25                 # tiny-first set; its color frames gate "done"

# --- sandbox-relative paths (match scannet.py main() defaults) ---------------
SANDBOX = Path(__file__).resolve().parents[2]          # .../missions/M-012
REPO = SANDBOX.parents[3]                               # .../blueberry (repo root)
DATA = SANDBOX / "runs" / "data" / "scannet"
DL_DIR = DATA / "_download"
ZIP_PATH = DL_DIR / "scannet1500.zip"
IMAGES_ROOT = DATA / "images"                          # scene.../color/x.jpg land here
INFO_DIR = DATA / "scene_info"
OUT_PAIRS = INFO_DIR / "scannet_test_1500.txt"         # scannet.FULL_PAIRS_TXT
FLAG = DATA / "scannet_done.flag"


def _write_flag(status: str, **fields) -> None:
    """Write the done_check sentinel LAST, carrying the outcome for the resume turn."""
    FLAG.parent.mkdir(parents=True, exist_ok=True)
    lines = ["STATUS=%s" % status]
    lines += ["%s=%s" % (k, v) for k, v in fields.items()]
    FLAG.write_text("\n".join(lines) + "\n", encoding="ascii")
    print("[fetch_scannet] wrote sentinel %s STATUS=%s" % (FLAG, status))


def _download_zip() -> Path:
    """Fetch scannet1500.zip via the integrity-checked, resumable fetch layer."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.fetch_verified import fetch  # noqa: E402

    DL_DIR.mkdir(parents=True, exist_ok=True)
    # expect="zip" -> testzip() CRC-walks every member; truncation is caught and
    # the .part discarded (never trusted by name). Resumable via curl -C -.
    dest = fetch(ZIP_URL, ZIP_PATH, expect="zip")
    size = dest.stat().st_size
    if size != ZIP_BYTES:
        raise RuntimeError(
            "zip size %d != pinned %d (source changed?)" % (size, ZIP_BYTES)
        )
    print("[fetch_scannet] zip OK: %s (%d bytes)" % (dest.name, size))
    return dest


def _extract_color_and_pairs(zip_path: Path) -> tuple[bytes, int]:
    """Extract ONLY the color frames (+ capture the pairs file bytes) from the zip.

    The leading ``scannet1500/`` component is stripped so the on-disk layout is
    ``images_root/sceneXXXX_00/color/<frame>.jpg`` -- which ``resolve_image``
    hits DIRECTLY (O(1), no full-tree rglob). depth/pose/intrinsic members are
    skipped (K + T come inline from the pair list), keeping the footprint small.
    Returns (pairs_file_bytes, n_color_extracted). Idempotent: an already-present
    same-or-larger file is not rewritten.
    """
    IMAGES_ROOT.mkdir(parents=True, exist_ok=True)
    pairs_bytes = b""
    n_color = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if not name.startswith(ZIP_TOPDIR):
                continue
            rel = name[len(ZIP_TOPDIR):]
            if not rel or rel.endswith("/"):
                continue
            # zip-traversal guard (M-011 fetch_images discipline)
            if rel.startswith("/") or ".." in rel.split("/"):
                continue
            if rel == PAIRS_NAME:
                pairs_bytes = zf.read(info)
                continue
            if "/color/" in rel and rel.lower().endswith(".jpg"):
                target = (IMAGES_ROOT / rel).resolve()
                if IMAGES_ROOT.resolve() not in target.parents:
                    continue
                if target.exists() and target.stat().st_size >= info.file_size > 0:
                    n_color += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    out.write(src.read())
                n_color += 1
    if not pairs_bytes:
        raise RuntimeError("%s not found inside the zip" % PAIRS_NAME)
    print("[fetch_scannet] extracted %d color frame(s) -> %s" % (n_color, IMAGES_ROOT))
    return pairs_bytes, n_color


def _normalize_pairs(pairs_bytes: bytes) -> int:
    """Rewrite the 36-col source into the loader's 38-col contract (insert rot=0).

    36 source cols (path0 path1 K0[9] K1[9] T[16]) -> 38 out cols
    (path0 path1 0 0 K0[9] K1[9] T[16]). A line that is not exactly 36 columns
    is a format error and fails loudly (the pair set is fixed -- no silent drop).
    """
    INFO_DIR.mkdir(parents=True, exist_ok=True)
    text = pairs_bytes.decode("utf-8", "replace")
    out_lines = []
    for lineno, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) != SRC_COLS:
            raise ValueError(
                "pairs_calibrated.txt:%d expected %d cols "
                "(path0 path1 K0[9] K1[9] T[16]), got %d"
                % (lineno + 1, SRC_COLS, len(cols))
            )
        path0, path1 = cols[0], cols[1]
        nums = cols[2:]                       # 34 numeric: K0(9) K1(9) T(16)
        out_lines.append(" ".join([path0, path1, "0", "0"] + nums))
    if len(out_lines) != N_PAIRS_EXPECTED:
        raise RuntimeError(
            "normalized %d pairs, expected %d" % (len(out_lines), N_PAIRS_EXPECTED)
        )
    OUT_PAIRS.write_text("\n".join(out_lines) + "\n", encoding="ascii")
    print("[fetch_scannet] normalized %d pairs -> %s" % (len(out_lines), OUT_PAIRS))
    return len(out_lines)


def _gate_tiny_images() -> tuple[int, int]:
    """Gate: every color frame of the FIRST 25 pairs resolves on disk.

    Uses the SAME ``data.scannet.resolve_image`` the matcher/oracle will use, so
    a pass here means the pipeline's own path resolution works (not just that
    some file exists). numpy-free (resolve_image is pure pathlib).
    """
    if str(SANDBOX / "src") not in sys.path:
        sys.path.insert(0, str(SANDBOX / "src"))
    from data.scannet import resolve_image  # noqa: E402

    wanted = []
    for raw in OUT_PAIRS.read_text().splitlines()[:TINY_LIMIT]:
        cols = raw.split()
        wanted.append(cols[0])
        wanted.append(cols[1])
    found = sum(1 for ip in wanted if resolve_image(IMAGES_ROOT, ip) is not None)
    print("[fetch_scannet] tiny color frames resolved %d/%d" % (found, len(wanted)))
    return found, len(wanted)


def main() -> int:
    print("[fetch_scannet] START (detached, host, net+stdlib, single-process)")
    try:
        zip_path = _download_zip()
        pairs_bytes, n_color = _extract_color_and_pairs(zip_path)
        n_pairs = _normalize_pairs(pairs_bytes)
        found, total = _gate_tiny_images()
        if found != total:
            _write_flag("FAIL", reason="tiny_images_incomplete",
                        tiny="%d/%d" % (found, total), n_pairs=n_pairs,
                        n_color=n_color)
            return 1
        _write_flag("OK", n_pairs=n_pairs, n_color=n_color,
                    tiny="%d/%d" % (found, total), zip_bytes=ZIP_BYTES,
                    out_pairs="runs/data/scannet/scene_info/scannet_test_1500.txt",
                    images_root="runs/data/scannet/images")
        print("[fetch_scannet] DONE OK")
        return 0
    except Exception as exc:  # noqa: BLE001 - sentinel must ALWAYS be written
        print("[fetch_scannet] ERROR:", exc)
        traceback.print_exc()
        _write_flag("FAIL", reason=str(exc).replace("\n", " ")[:200])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
