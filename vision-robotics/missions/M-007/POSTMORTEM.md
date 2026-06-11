# Mission M-007 — postmortem

**Title**: DPV-SLAM++ on KITTI Odometry seq 00 + 09 with trajectory polyline overlaid on Karlsruhe Google Earth aerial
**Status**: failed (budget exhausted — near-miss)
**Started**: 2026-05-30T18:30:00Z
**Finished**: 2026-05-31T04:40:00Z
**Iterations used**: 22 / 22 (terminal guard at iter 23)
**Pillar**: vision-robotics (first mission) · **Lead**: Jaehyun Lee · **From**: B-004.card-4

## Goal
- Metric: `ate_rmse_kitti_avg_m` (avg ATE-RMSE across KITTI seq 00 + 09, evo_ape Sim3)
- Baseline: none (first mission in pillar)
- Target: `le` 27.0 m (DPV-SLAM++ paper Table 3 reports 25.76 m on 00–10 avg; 5% reproduction tolerance)
- **Achieved: NOT MEASURED (null)** — the evo_ape eval (Step 4/6) never ran; the budget ended one invocation short.

## Approach
Promoted from B-004.card-4 as the deliberate **counter-design to M-006** (which died at iter 19 on the
WSL2 CUDA-IPC wall). DPV-SLAM++ was chosen specifically because it is (a) single-process — no
`torch.multiprocessing.spawn` of CUDA tensors, so it cannot hit the M-006 wall; (b) light on VRAM
(5–7 GB, comfortable on the RTX 3080 Laptop 16 GB); and (c) produces a layperson-judgeable visual
artifact (does the car close the loop on the aerial?). The build was host-first (BuildKit GPU intent,
sm_86 cross-compile via `TORCH_CUDA_ARCH_LIST=8.6`), the single-process invariant was enforced by a
deterministic static `probe_no_cuda_ipc.py` BUILD GATE (v3-C oracle), and KITTI seq 00/09 color frames
were assembled from the raw per-drive archives to fit the disk budget.

## What worked
- **The single-process counter-design held.** The `probe_no_cuda_ipc.py` gate PASSED
  (`single_process_cuda_safe: true`, `cpu_fence_ok: true`, no unaudited runtime mp call sites). DPV-SLAM++
  was statically proven not to share live CUDA tensors across process boundaries — the M-006 trap was
  decisively avoided, exactly as the pillar charter and host memo require.
- **The full environment built GREEN end-to-end** (iter 14): torch 2.3.1+cu121, the dpvo nvcc **sm_86**
  CUDA-extension wheel, the dpretrieval DBoW C++/cmake wheel, the DBoW2 submodule install, and the probe
  gate. The sm_86 cross-compile with no build-time GPU worked.
- **KITTI seq 00 + 09 staged correctly** (iter 18): image_2 COLOR (Trap #1), 4541 + 1591 frames matching
  the GT pose counts, assembled from raw drives within the disk budget.
- **Both SLAM runs completed successfully** (iter 22, RUN_EXIT=0): real, **NaN-free**, **no-tracking-lost**,
  **on-time** TUM trajectories for both sequences — seq 00 (2271 poses, 309.6 s, 11 loop closures,
  start↔end 9.37 m) and seq 09 (796 poses, 107.0 s, start↔end 42.96 m). Three hard constraints
  (no-NaN, no-tracking-lost, wall-clock ≪ 1 h/seq) are satisfied by the run itself.

## What didn't (or what's still uncertain)
- **Primary metric never measured.** ATE-RMSE requires Step 4/6 (`evaluate_kitti.py` → evo_ape →
  MEASURED-001.json). The budget hit 0 at the end of the Step-3 run (iter 22), so the eval, the aerial
  overlay (Step 5), and the Shape-B artifact (Step 6) were all unreachable under strict
  one-transition-per-turn. The trajectories exist on disk; the number does not.
- **Seq 09 fired ZERO loop closures (Finding #12 — algorithmic, not plumbing).** Both backends loaded
  correctly (seq 00 fired 11), but at the default `BACKEND_THRESH 32.0` + stride 2, seq 09's revisit was
  not detected (start↔end 42.96 m apart). The **visible loop-closure hard-constraint** — the layperson
  visual oracle, the whole point of the mission — is therefore **at risk**, and there was no budget left
  to retune. This is the genuine SLAM question, independent of the unmeasured ATE.
- **Budget consumed by an environment trap chain.** Iters 2–22 were dominated by a **7-deep sequential
  single-package trap chain** (#5 compose `build.gpus` reject, #6 wget/unzip, #7 libopencv-dev, #8 DBoW2
  submodule, #9 probe false-positive, #10 KITTI frame-range, #11 loop_closure missing `__init__.py`),
  each costing ~2 iters. This reproduces the **M-006 failure mode** — env/packaging plumbing dominating
  the budget — merely displaced from the CUDA-IPC wall to dependency packaging.

## Honest caveats
- Achieved metric is a true **null**, not a 0 — no simulated/estimated ATE is recorded (no-simulated-measurements rule).
- Spec hard-constraint #3's literal "`gpus: all` under `build:`" was relaxed (host Compose v2.37.1-desktop.1
  hard-rejects the key); its **intent** (sm_86 kernels actually built for the 3080) was satisfied via
  `TORCH_CUDA_ARCH_LIST=8.6`. Trap #5.
- The KITTI raw drive 0027 zip is 18.35 GB — transiently exceeds `host_requirements.disk_gb: 12` (435 GB
  free on D:, deleted post-extract → ~3 GB steady state; no smaller official color source exists). Trap #10.
- Monocular only (no LiDAR/IMU); KITTI is daytime/dry/well-lit; DPV-SLAM++ is up-to-scale and relies on
  the camera intrinsics + Sim3 alignment to recover metric scale (known monocular scale drift).
- Even had ATE been measured, the seq-09 loop-closure visual oracle would likely have failed at the
  default thresholds (Finding #12) — so a `pass_overall` was not within reach this mission regardless.

## Next mission candidates
- **M-008 (cheapest, highest-value): measure ATE from the existing trajectories.** The env is built, the
  KITTI data is staged, and both `trajectory.tum` files are on disk — a single `evo_ape` run produces the
  missing primary metric. Budget this as a 3–4 iter mission, not a 22-iter one.
- **Seq-09 loop-closure retune (Finding #12):** stride 1 (denser revisit sampling), lower `BACKEND_THRESH`,
  or inspect whether seq 09's loop falls inside the retained patch-graph window — to satisfy the visible
  loop-closure oracle.
- **Process fix for the pillar:** front-load a single `docker compose build` smoke + a 50-frame dry-run
  into one early iter (or raise the build-phase budget), so a sequential one-package trap chain doesn't
  each cost a full plan→execute→run round-trip. M-006 + M-007 are now two data points that env bring-up,
  not the algorithm, is the budget sink in this pillar.
