# M-008 — sandbox memory file (living)

## Mission charter

**Title**: M-007 eval recovery — measure ATE-RMSE on existing DPV-SLAM++ KITTI trajectories (no re-run, no Docker)

**Pillar**: vision-robotics
**Lead**: Jaehyun Lee
**Promoted from**: M-007 follow-up (failure recovery), inheriting the
B-004.card-4 thesis but with a narrower 5-iter eval scope.

**Primary metric**: `ate_rmse_kitti_avg_m` ≤ 27.0 m (avg across seq 00 + 09)

**Hard constraints** (all must hold for `pass_overall`):
- Do NOT re-run DPV-SLAM++ (the trajectories already exist on disk)
- Do NOT build a Docker image (evo + numpy + tiny HTML are pure Python)
- Avg ATE-RMSE ≤ 27 m on KITTI 00 + 09 (Sim3-aligned, paper anchor 25.76 m)
- `overlay.html` self-contained (Leaflet + Esri WorldImagery + KITTI georef)
- End-to-end wall-clock ≤ 5 minutes
- No simulated measurements — fail honestly if any input is missing

## Why this mission exists (read M-007 postmortem first)

M-007 ran DPV-SLAM++ end-to-end on KITTI 00 + 09 and produced real,
NaN-free trajectories at `../M-007/runs/MEASURED-001/{00,09}/trajectory.tum`.
But iters 2-22 were consumed by a 7-deep dependency-packaging trap chain
(#5-#11), leaving 0 budget for the evo_ape call.  This mission is the
3-4-iter pickup: measure what already exists.

**Inherited findings from M-007** (carry into postmortem):
- Seq 09 fired ZERO loop closures (M-007 CHANGELOG Finding #12) — so the
  visual oracle (loop snapping closed on aerial) may visibly fail even if
  numeric ATE passes.  Report both honestly; do NOT hide.
- Trajectories are Sim3-up-to-scale (monocular SLAM) — evo must use
  `--align --correct_scale` or the ATE number is meaningless.

## Known traps (carry-forward as we learn them)

- **Trap #1 (inherited from M-007 #1)**: KITTI poses are space-separated
  3×4 transforms per line.  evo's `--pose_relation translation_part` plus
  `--align --correct_scale` is the correct invocation for monocular SLAM.
- **Trap #2 (anticipated)**: M-007's download script may not have fetched
  the oxts GPS files (only image_2 + poses + calib were guaranteed).
  Fall back to hardcoded Karlsruhe origin (49.0069°N, 8.4037°E, UTM
  zone 32U) if oxts is missing.  Surface in postmortem.
- **Trap #3 (anticipated)**: Esri WorldImagery tile URL may rate-limit.
  Either fetch tiles once and inline as base64, or accept that the
  artifact needs network for first view (postmortem either way).

## Iter log (filled by mission executor)

(empty — mission is queued)

## Honest caveats to surface in postmortem

- Eval-only mission: tests the meta-pipeline recovery pattern, NOT the
  algorithm.  DPV-SLAM++ quality assessment lives in M-007's postmortem.
- Seq 09's loop closure absence means the visual oracle may fail even
  if numeric passes — that's an honest property of THIS run, not a bug.
- Sim3 alignment is standard for monocular SLAM eval, but it does
  silently absorb scale drift — the secondary metric `scale_drift_seq00`
  surfaces this explicitly so the reader can judge.
- No GPU touched: this mission proves nothing about CUDA / sm_86 / WSL2.
