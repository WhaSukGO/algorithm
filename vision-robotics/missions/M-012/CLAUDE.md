# Mission M-012 — operating manual (the lab's FIRST real v3.3 mission)

Greenfield sandbox: `algorithm/vision-robotics/missions/M-012/`. You may only
modify files under this directory (+ the spec, CHANGELOG, and the append-only
findings ledger on terminal — see MISSION_PROMPT §finding-emission).

## What this mission is

A **generalization test (Rung-4 attempt)** of M-011's result. M-011 showed a
differentiable IRLS essential-matrix refinement BEATS cv2-RANSAC pose AUC@5 by
+0.0279 on MegaDepth-1500 (finding **F-008**, asset **A-001**). The agenda's
**BET-1** claims that win generalizes. This mission tests exactly that on a SECOND
benchmark, **ScanNet-1500 (indoor)**, with the **same engine and NO re-tuning**.

This is the lab's first mission to run end-to-end through all four organs. Its
`done` will be gated by the independent evaluator (Organ ①) re-running the oracle.

## The hypothesis you are testing (Organ ②)

> A-001's differentiable IRLS pose refinement, applied to frozen SuperPoint+LightGlue
> matches on ScanNet-1500 **without re-tuning**, beats cv2-RANSAC pose AUC@5
> (`delta_vs_baseline >= +0.01`). Falsified if `delta <= 0`.

**Either outcome advances the lab** (Organ ②): confirmed → Rung 4 (the win
generalizes); falsified → a real finding ("the M-011 win is MegaDepth/outdoor-specific")
that updates BET-1's `evidence_against`. Do NOT chase the target by tuning — the
scientific value is in an honest generalization test. **Re-tuning hyperparameters
for ScanNet would INVALIDATE the experiment** (it would no longer test generalization).

## Reuse, don't reinvent (Organ ③ — builds_on A-001, F-008)

- **Copy M-011's solver**, do not rewrite it: `algorithm/vision-robotics/missions/M-011/src/pose/diff_irls.py`
  (the A-001 reference impl for two-view pose) and its baseline
  `src/pose/baseline_ransac.py`, matcher wrapper `src/matching/frozen_matcher.py`,
  metric `src/metrics/pose_auc.py`. Use them with **identical hyperparameters and
  RANSAC seed** as M-011. The ONLY thing that changes is the dataset (ScanNet-1500
  instead of MegaDepth-1500).
- Read M-011's `POSTMORTEM.md` and `CHANGELOG.md` first — they contain the
  solver's gotchas (iter-14 NO-GO defect that was reverted, the keep-best fallback).

## Hard constraints (these gate the oracle)

1. `differentiable_ok` true on ALL ScanNet-1500 pairs (autograd end-to-end through
   the pose estimate).
2. **Identical frozen SuperPoint+LightGlue matches + RANSAC seed as M-011.** No
   re-tuning. Apples-to-apples or it is not a generalization test.
3. The oracle (`tests/eval_pose_auc.py --dataset scannet1500 --json`) must be
   DETERMINISTIC (same matches + seed → same AUC byte-for-byte). The evaluator
   re-runs it; if it is flaky, the verdict will refute.

## Data acquisition (turn-free — Organ infra)

ScanNet-1500 test pairs + images: fetch with `tools/fetch_verified.py` (integrity
checked) and park on a `pending_job` / `blocked` status so the download costs ZERO
research turns (Layer A). NEVER babysit a download. Tiny-first: prove the pipeline
on ~10 pairs before the full 1500. See memory `feedback_acquisition_turn_free`.

### Data source PINNED (iter 7 — verified live, this is GROUND TRUTH not assumption)

- **One self-contained bundle:** `https://cvg-data.inf.ethz.ch/scannet/scannet1500.zip`
  — **1090199227 bytes** (HEAD, build 2024-01-24), ETH CVG, plain HTTPS so
  `curl` fetches it directly (no Drive interstitial). This is the glue-factory /
  cvg ScanNet1500 eval bundle. Fetched host-side via `tools.fetch_verified`
  (`expect="zip"` → full per-member CRC walk) by `src/setup/fetch_scannet.py`.
  The fetch runs on the **HOST** (not in-container): the source is curl-able and
  `tools/fetch_verified` lives at the repo root, which is NOT mounted into the
  sandbox container.
- **Internal layout (read from the zip's own central directory):**
  `scannet1500/pairs_calibrated.txt` (the 1500-pair list) + per-scene
  `sceneXXXX_00/color/<frame>.jpg` (+ depth/pose/intrinsic, which we SKIP — K & T
  are inline in the pair list). fetch_scannet.py strips the leading
  `scannet1500/` so on disk it is `runs/data/scannet/images/sceneXXXX_00/color/<frame>.jpg`
  → `resolve_image` direct-hits (no rglob).
- **CORRECTION to the Step-4 loader's provisional assumptions (pinned forever):**
  1. `pairs_calibrated.txt` is **36 columns**, NOT 38: the real schema is
     `path0 path1 K0[9] K1[9] T_0to1[16]` with **NO `rot0 rot1` flags**.
     fetch_scannet.py normalizes it into the loader's documented 38-col contract
     by inserting `0 0` (rot=0 for upright ScanNet color, exactly as the loader
     docstring states) and writes the canonical `scene_info/scannet_test_1500.txt`.
     The verbatim Step-4 loader (`src/data/scannet.py`) is therefore UNCHANGED.
  2. K is calibrated for **native ~1296×968** color (fx≈1165, cx≈649, cy≈484),
     **NOT 640×480**. The no-resize invariant still holds: the bundle ships each
     scene's native frames TOGETHER with their K and the matcher consumes both
     unresized, so K↔pixels agree (apples-to-apples by construction). The
     `scannet.py` docstring's "640×480" wording is stale but harmless (the loader
     is resolution-agnostic — it only carries K + paths). The epipolar-overlay
     eyeball check on the tiny set still applies before trusting any AUC gain.
- **done_check / resume:** sentinel `runs/data/scannet/scannet_done.flag`
  (STATUS=OK|FAIL, written LAST). OK ⇒ Step 6 (oracle dispatch); FAIL/timeout ⇒
  planning. `mission.ps1` runs the done_check via `cmd /c` (so it is an
  `if exist … (exit 0) else (exit 1)` one-liner).

## Host

RTX 3080 Laptop 16GB, single-process GPU (this is single-process — no CUDA-IPC
risk, unlike SLAM missions). Use `blueberry-base:latest`. Env is invisible
plumbing, never a celebrated result.

## v3.3 flow reminder

queued → planning → executing → measuring → **verifying** (independent evaluator
re-runs the oracle) → evaluating → done (confirmed|falsified). On terminal, append
one finding to `lab/knowledge/findings.jsonl` and note in the postmortem whether
BET-1 should be updated (the Director runs `/agenda fold M-012`).
