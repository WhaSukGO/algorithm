# Mission M-006 — postmortem

**Title**: Interactive WebGL Gaussian-splat of Replica office_0 with Replay vs Free-cam toggle (MonoGS + counterfactual fly-through)
**Status**: failed
**Started**: 2026-05-30T14:00:00Z
**Finished**: 2026-05-30T23:50:00Z
**Iterations used**: 19 / 20 (budget 1 remaining; failed on a host-platform blocker, not budget)

## Goal
- Metric: `psnr_replica_office0_holdout_mean`
- Baseline: none (greenfield)
- Target: `ge` 33.0 dB
- Achieved: **not measured** — no `.ply` was produced, so no novel-view PSNR exists. We refuse to report a fabricated number (mission rule: *no simulated measurements*).

## Approach
Run MonoGS (Gaussian Splatting SLAM, CVPR 2024) monocular on Replica office_0, hold out every 5th frame for novel-view PSNR/SSIM/LPIPS, and ship the resulting `.ply` in a self-contained WebGL viewer with Replay + Free-cam modes — the M-006 innovation being that the numeric oracle and the visual oracle read the *same* `.ply`. The work was pinned to MonoGS commit `6c9254c` and containerized (CUDA 11.8 devel base, sm_86 cross-compiled kernels) on the host RTX 3080 Laptop 16 GB.

## What worked
- **The entire build/environment stack — 12 distinct traps cleared.** Authored a local Dockerfile + compose (MonoGS ships no Dockerfile, Trap #4); cross-compiled the custom diff-gaussian-rasterization + simple-knn CUDA kernels for sm_86 with no build-time GPU (Traps #1/#1a); fixed PEP-517 build isolation (Trap #5); staged the 2000-frame Replica office_0 dataset idempotently (Trap #2/#6); closed the full app-dependency gap — wandb/glfw/PyOpenGL/imgviz/glm (Traps #9/#11) — and the NumPy-2-vs-torch-2.0.1 ABI conflict with a pinned, consistent stack (Trap #10); and made the build-time sanity gate GPU-free so it stops over-reaching for a CUDA-gated import (Trap #12). Final image `blueberry-m006-monogs:latest` builds GREEN and verifiably imports the whole stack.
- **Authored the missing monocular-Replica config** (MonoGS ships mono=TUM-only, Replica=RGB-D-only; Trap #8) as a flat, self-contained YAML, with the depth-gating semantics traced through the source to prove it stays a *true* monocular run.
- **A thin, drift-resistant CLI wrapper** (`src/run_monogs.py`) that drives the unmodified `slam.py --eval` and discovers artifacts, deliberately importing no MonoGS internals (Trap #7).
- **MonoGS actually started** (iter 17): config parsed, dataset loaded, `training_setup` ran, backend spawned — past every prior failure point.

## What didn't (or what's still uncertain)
- **The run never produced a `.ply`.** MonoGS spawns its backend as a *separate process* (`mp.set_start_method("spawn")`, unconditional `mp.Process`) and shares the Gaussian **CUDA tensors** across that boundary via **CUDA IPC**. The spawned child dies with `CUDA error: invalid resource handle` at `torch ... _new_shared_cuda`, and the frontend then hangs on the dead backend.
- **Root cause is the host platform (Trap #14).** The Docker host runs the WSL2 kernel (`6.6.87.2-microsoft-standard-WSL2`), and **CUDA IPC (`cudaIpc*`) is unsupported on WSL2**. `ipc: host` (iter 18) was necessary but not sufficient — it shares `/dev/shm` but cannot supply the GPU-driver IPC capability WSL2 lacks. The failure is identical with and without it.
- **No fix existed within the mission's constraints.** `single_thread` does not gate the spawn (verified); no config/compose/env flag avoids the CUDA-IPC path; the only code-level fix — running frontend+backend in one process — is a change to MonoGS's core process model, which the Step-2 plan explicitly forbids.
- **Downstream Steps 3–6 (eval harness, viewer, measure, artifact) were never reached**, so the central M-006 thesis (same `.ply` feeds both oracles) remains unproven in practice — though the path to it was fully scaffolded.

## Honest caveats
- This is an **infrastructure/platform failure, not a research-quality failure**: MonoGS's algorithm was never exercised, so we learned nothing about the 33 dB monocular-Replica floor (the real open research risk we expected to hit — the paper's 39.95 dB office_0 anchor is the RGB-D number).
- The diagnosis is empirically grounded *for this host*: CUDA IPC tensor sharing fails here even with `ipc: host`, consistent with the documented WSL2 limitation. We did not test a native-Linux host to confirm the run would otherwise succeed.
- Single scene (office_0), monocular RGB, synthetic data — all the originally-planned caveats still apply and are now moot, since no measurement was made.
- Nineteen iterations were spent almost entirely on environment/runtime plumbing. The lesson for the lab: **probe the host's CUDA-IPC support before committing to a multiprocess SLAM stack** — this single check up front would have reframed the whole mission on day one.

