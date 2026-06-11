# Mission M-008 — postmortem (sandbox copy)

**Title**: M-007 eval recovery — measure ATE-RMSE on existing DPV-SLAM++ KITTI trajectories (no re-run, no Docker, evo + Leaflet only)
**Status**: failed (target not met — but a complete, honest deliverable set; see "Why 'failed' is the right verdict")
**Started**: 2026-05-31T01:50:00Z
**Finished**: 2026-05-31T08:00:00Z
**Iterations used**: 8 / 8

## Goal
- Metric: `ate_rmse_kitti_avg_m` (avg ATE-RMSE across KITTI seq 00 + 09, Sim3-aligned)
- Baseline: none (recovery mission — measures M-007's stranded outputs)
- Target: `le 27.0` m (paper anchor: DPV-SLAM++ ECCV'24 Table 3 = 25.76 m avg on 00–10, +5% reproduction tolerance)
- **Achieved: 40.3796 m → target NOT met**
  - seq 00: **8.2438 m** (excellent — within the spirit of the paper number)
  - seq 09: **72.5154 m** (heavy drift — zero loop closures)

## Approach
M-007 ran DPV-SLAM++ to completion and left real, NaN-free trajectories on disk
(`../M-007/runs/MEASURED-001/{00,09}/trajectory.tum`) but exhausted its budget
one `evo_ape` call short of the actual measurement. M-008 is the narrow pickup:
no Docker, no SLAM re-run — just `pip install evo`, compute Sim3-aligned
(`--correct_scale`) ATE-RMSE per sequence with evo's Python API, and render a
self-contained Leaflet aerial overlay of the trajectories over Karlsruhe
satellite imagery. The mission's real thesis is the **recovery pattern**: when a
precursor mission's algorithm worked but the meta-pipeline starved, ship a
narrow follow-up that completes the measurement instead of re-running the whole
stack.

## What worked
- **The recovery pattern itself.** 8 cheap iterations (all < 5 s of compute,
  pure host venv, no GPU, no Docker) turned M-007's stranded trajectories into a
  real, defensible measurement. This is the template for the budget-exhaustion
  failure family (M-006 MonoGS, M-007 DPV-SLAM++): measure what already exists
  before spending iterations re-running it.
- **seq 00 reproduces well**: 8.24 m ATE-RMSE where loop closure fires. Sim3
  scale recovery was mandatory and worked — the raw monocular trajectory is at
  ~1/11 metric scale (scale factor ×11.04); an unaligned ATE would have been
  meaningless.
- **Both oracles agree on the data, disagree on the story** (see below) — and we
  surfaced that instead of hiding it. The numeric oracle (`src/eval_kitti.py`)
  and the visual oracle (`runs/MEASURED-001/overlay.html`) read the same aligned
  trajectory, so the drawn drift equals the measured drift.
- **Self-contained visual artifact**: `overlay.html` (1.2 MB) with Leaflet 1.9.4
  + 36 base64-inlined Esri WorldImagery tiles — opens with no network, no CDN.

## What didn't (or what's still uncertain)
- **seq 09 misses badly (72.5 m)** and dominates the average. This is the direct,
  anticipated consequence of M-007 Finding #12: **seq 09 fired ZERO loop
  closures**. Its GT is a closed loop (start/end gap 9.27 m) but the aligned
  estimate drifts to a 243.68 m end-gap and never snaps shut. The spec's
  hard_constraint #3 called this exact outcome in advance.
- **Numeric-vs-visual oracle divergence (the subtle finding):** even seq 00,
  with an excellent 8.24 m ATE, does NOT visibly close its loop on the aerial —
  a 103.4 m residual end-gap on a multi-km loop. Sim3 alignment spreads error
  over the whole path, flattering the scalar ATE; the visual oracle exposes the
  un-closed loop the scalar hides. A trajectory can pass on ATE and still look
  un-converged. Keep both oracles.
- **No survey-grade georeferencing.** M-007 fetched no oxts GPS (Trap #2
  confirmed: `sequences/` dir absent), so the overlay anchors at the hardcoded
  Karlsruhe origin (49.0069°N, 8.4037°E), heading-North, equirectangular. The
  overlay is shape/loop-closure-meaningful, NOT absolute placement.

## Why "failed" is the right verdict (not "done")
The ATE is **frozen**: re-running DPV-SLAM++ is forbidden by hard_constraint #1,
so 40.38 m cannot be improved within this mission. 40.38 > 27.0 ⇒ `target_met =
false` ⇒ terminal `failed`. This is an honest failure with a complete deliverable
set (numeric artifact + visual overlay + this postmortem), NOT a broken mission.
The recovery *pattern* succeeded; the *metric* did not pass, because the
underlying run (seq 09 zero-LC) genuinely doesn't hit the paper number on this
2-sequence subset.

## Honest caveats
- Eval-only mission: it validates the meta-pipeline recovery pattern, NOT
  DPV-SLAM++ quality. The algorithm verdict lives in M-007's postmortem.
- seq 09's zero loop closures is an honest property of THIS run/dataset subset,
  surfaced not suppressed; the paper's 25.76 m is an average over 00–10, not
  this 00+09 pair.
- Sim3 `--correct_scale` silently absorbs scale drift; `scale_drift_seq00`
  (10.044) is reported explicitly so the reader can judge.
- `loop_closed` is a deterministic geometric proxy (M-007's tracking.log emits
  only a SUMMARY JSON, no per-event LC lines); the authoritative seq 09 zero-LC
  source is M-007 Finding #12.
- No GPU/CUDA/WSL2 touched — this mission proves nothing about the host stack.
