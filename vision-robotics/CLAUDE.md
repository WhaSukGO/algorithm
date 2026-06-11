# `vision-robotics` pillar — operating manual

Robotics-flavoured vision: SLAM (visual / LiDAR / inertial), state estimation,
factor-graph optimisation, sensor calibration, and the controlled introduction
of neural priors into otherwise classical robotics pipelines. Pillar lead:
**Jaehyun Lee** (CMU PhD, ex-Skydio Autonomy).

## What this pillar exists for

The pillar that ships missions where a 6-DoF pose stream (camera, LiDAR, IMU
fused) is the primary deliverable, and a trajectory + map are the things you
look at. Counter-paired to the `3d-shape` pillar: that one judges by the
rendered scene; this one judges by the trajectory.

## Hard rules

- **Environment is baseline, not a result.** Never spend mission iterations
  (or celebrate) docker/dataset plumbing. `FROM blueberry-base:latest`
  (official torch+CUDA, see `algorithm/_base/`) — do NOT pip-install torch
  from a bare cuda image (that was the M-007 dependency-hell path that ate
  ~14 iters). Dataset: tiny-slice first, prove the pipeline, then fetch full
  (backgrounded). See `framework/MISSION_PROMPT.md` Step 0 and the
  [[feedback-env-is-baseline]] memo.
- **Single-process CUDA only.** This dev host runs Docker on **WSL2**, which
  does NOT support CUDA IPC across spawned processes (see
  [[host_wsl2_no_cuda_ipc]] memo; M-006 burned 19/20 iters confirming this).
  Any mission spec MUST verify upstream that the algorithm doesn't rely on
  `torch.multiprocessing.spawn` with shared CUDA tensors before pinning a
  commit. DPV-SLAM++ (the M-007 pick) is single-process by design.
- **Build-time GPU: do NOT use `build.gpus`.** M-007 Trap #5 proved this
  host's Docker Compose (v2.37.1-desktop.1) HARD-REJECTS `gpus:` under
  `build:` ("Additional property gpus is not allowed"). It is not needed
  anyway: CUDA extensions cross-compile for sm_86 from the
  `TORCH_CUDA_ARCH_LIST=8.6` ENV (baked into `blueberry-base`), with no
  build-time GPU. Keep the GPU reservation under runtime `deploy.resources`
  only. (This corrects the earlier "host-first GPU at build" wording, which
  was wrong for this host.)
- **Iter 1 host pre-flight is mandatory.** Per the M-003 P1 framework patch
  in `framework/MISSION_PROMPT.md`, the very first transition runs the spec's
  `preflight_command` and fails fast on host incompatibility. Don't enter
  the plan/execute loop without a green pre-flight.
- **Trajectory is the artifact.** Every mission emits a TUM-format trajectory
  file per evaluated sequence under `runs/MEASURED-NNN/<seq>/trajectory.tum`,
  plus a visual overlay (aerial photo polyline, or Three.js for indoor scenes)
  at `runs/MEASURED-NNN/overlay.html`. Numeric oracle (ATE / RPE via evo) and
  visual oracle (the overlay) read the SAME trajectory file.

## Standard sandbox layout

```
algorithm/vision-robotics/missions/M-NNN/
  CLAUDE.md                # mission charter + per-mission traps
  CHANGELOG.md             # iter-by-iter notes
  Dockerfile               # CUDA devel base + BuildKit GPU
  docker-compose.yml       # gpus: all (build + runtime), pillar-relative working_dir
  src/
    setup/
      install_<algo>.sh    # pinned commit, --no-build-isolation for CUDA kernels
      download_<dataset>.py
    run_<algo>.py          # single-process inference loop
  tests/
    eval_<benchmark>.py    # evo-based oracle: ATE/RPE
    render_overlay.py      # aerial/Three.js viewer authoring
  runs/
    .gitkeep
    data/                  # gitignored + sync-excluded; raw benchmark data
    build_iter<N>.log
    MEASURED-NNN.json      # Shape B artifact
    MEASURED-NNN/
      <seq>/trajectory.tum
      <seq>/tracking.log
      overlay.html
      tiles/               # cached satellite tiles for offline view
```

## Carry-forward traps (filled as missions discover them)

- (none yet — first mission is M-007)
