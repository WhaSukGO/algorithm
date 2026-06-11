# Mission M-013 — operating manual (A2: is the M-011 beat robust to a STRONG baseline?)

Greenfield sandbox: `algorithm/vision-robotics/missions/M-013/`. Edit only here
(+ spec, CHANGELOG, append-only findings ledger on terminal).

## What this mission is

The audit's sharpest doubt about M-011's win (F-008): the +0.0279 AUC@5 beat was vs
**cv2-RANSAC, a weak baseline**. This mission re-runs the *identical* comparison on
MegaDepth-1500 but swaps the baseline for **MAGSAC++** (`cv2.USAC_MAGSAC`), a modern
robust estimator. Serves **BET-1**.

- **Confirmed (delta ≥ +0.01 vs MAGSAC++)** → the differentiable refinement beats a
  *strong* classical solver → a much more defensible result (toward Rung 4).
- **Falsified (delta ≤ 0)** → honest: the M-011 gain was largely vs a weak baseline.
  Either way the lab learns the true strength of the beat.

## Hypothesis (Organ ②)
> A-001's differentiable IRLS pose refinement on frozen SuperPoint+LightGlue matches
> (MegaDepth-1500, M-011's EXACT config + seed) beats **MAGSAC++** pose AUC@5 by
> ≥ +0.01. Falsified if delta ≤ 0.

## Reuse, don't reinvent (Organ ③ — builds_on A-001, F-008)
Copy M-011's solver/matcher/metric **verbatim**:
`algorithm/vision-robotics/missions/M-011/src/{pose/diff_irls.py, pose/baseline_ransac.py,
matching/frozen_matcher.py, metrics/pose_auc.py}` and `tests/eval_pose_auc.py`.
**The ONLY change:** the baseline solver switches from `cv2.findEssentialMat(...,
cv2.RANSAC, ...)` to `cv2.USAC_MAGSAC` (same threshold/confidence/maxIters as M-011's
RANSAC — no other tuning). Ours (diff-IRLS) stays byte-identical and consumes the
SAME frozen matches per pair (apples-to-apples).

## Carry-forward trap (discovered iter 8)
`src/pose/diff_irls.py` imports `baseline_ransac` at top level as its RANSAC
**initialisation** (`estimate_pose_ransac`, used for init only, never re-scored).
So `baseline_ransac.py` MUST be present in-sandbox even though this is a *magsac*
mission — it is part of "ours" (keeps the diff-IRLS init byte-identical to M-011),
NOT the compared baseline. The compared baseline is still MAGSAC++ (selected by the
oracle's `--baseline magsac`). Tiny-first sanity (iter 8) reproduced M-011's tiny
ours-AUC@5 = 0.6023 exactly and found MAGSAC++ tiny AUC@5 = 0.6896 (strong).

## Docker-invocation trap (discovered iter 9)
Run docker from **PowerShell**, never Git Bash: MSYS path-mangling rewrites
`-w /workspace` into `C:/Program Files/Git/workspace` (exit 125). The full
oracle reuses M-011's image directly (`docker run --rm -v
D:/blueberry/algorithm/vision-robotics/missions/M-013:/workspace -w /workspace
-e PYTHONUTF8=1 blueberry-m011-pose:latest python tests/eval_pose_auc.py
--baseline magsac --out runs/MEASURED-001/metrics.json`) rather than `docker
compose run` (which would rebuild blueberry-m013-pose). Long runs are launched
OS-detached (`Start-Process cmd.exe -WindowStyle Hidden`), NOT Bash
`run_in_background` (that gets SIGKILLed ~100s in — [[gotcha_docker_detached_launch]]),
and parked via `pending_job` keyed on a `runs/MEASURED-001/DONE.flag` sentinel.

## Hard constraints (gate the oracle)
1. `differentiable_ok` true on all posable pairs.
2. Identical frozen SuperPoint+LightGlue matches + seed as M-011 — NO re-tuning of
   diff-IRLS hyperparameters. Only the baseline solver family changes.
3. baseline (MAGSAC++) and ours consume the SAME correspondences per pair.

## Oracle contract (pinned — learned from M-012)
`tests/eval_pose_auc.py` MUST **exit 0 on any clean run** (target met OR cleanly
missed); pass/fail vs target lives in the JSON, never the exit code. (M-012's
falsification was un-certifiable until this was fixed — see
[[gotcha_oracle_exit_mirrors_target]].) A long oracle re-run (incl. the evaluator's
verify) should be parked **turn-free** (`pending_job`/`blocked`, resume_step) so the
per-turn watchdog never kills a silent docker run.

## Data
MegaDepth-1500 — reuse M-011's fetch (`tools/fetch_verified.py`, turn-free `blocked`).
Tiny-first (~10 pairs) before full 1500. blueberry-base:latest, single-process GPU.

## v3.3 flow
queued → planning → executing → measuring → verifying (independent evaluator
re-runs the oracle) → evaluating → done (confirmed|falsified). Emit one finding;
postmortem notes BET-1 update; Director runs `/agenda fold M-013`.
