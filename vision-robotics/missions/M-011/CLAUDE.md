# M-011 — sandbox memory file (living)

## Mission charter

**Title**: Differentiable robust two-view pose refinement that BEATS frozen
SuperPoint+LightGlue + cv2-RANSAC pose AUC on MegaDepth-1500.

**Pillar**: vision-robotics. **Lead**: Jaehyun Lee.
**Primary metric**: `pose_auc5_gain_vs_ransac_baseline` ≥ +0.01 (ours minus the
matcher+RANSAC baseline, AUC@5°, identical correspondences, same split).

## WHY THIS MISSION EXISTS (read docs/research-altitude.md first)

The lab has NEVER beaten an external baseline. Its best line (M-002/004/005)
reached differentiable *parity* with SimpleITK (Rung 2-3); its only beat-attempt
(M-001) lost. This mission is the lab's first deliberate attempt to reach
**Rung 3-4: beat an external baseline**, by generalizing the M-002/004
implicit-differentiation engine to a NEW task — two-view relative pose.

**The mission is NOT "run LightGlue and report AUC" (that is Rung-1 reproduction,
forbidden).** The deliverable is a POSITIVE signed AUC gain of a lab-made
differentiable robust pose solver over the standard cv2-RANSAC solver, on the
SAME correspondences. A measured honest negative (gain ≤ 0, with evidence and a
correct apples-to-apples comparison) is still a valid Rung-3 result — do NOT
manufacture a gain by weakening the baseline.

## The experiment (apples-to-apples — the integrity spine)

1. FROZEN pretrained SuperPoint+LightGlue (cvg/LightGlue, pinned commit) →
   correspondences on a fixed MegaDepth-1500 pair list. Matcher is NEVER
   retrained/tuned.
2. EXTERNAL baseline: `cv2.findEssentialMat(pts1, pts2, K, RANSAC)` +
   `cv2.recoverPose` → relative pose → AUC@5/10/20 (standard protocol:
   rotation+translation angular error, AUC over the error CDF).
3. LAB CONTRIBUTION (the only new code on the science path): a DIFFERENTIABLE
   robust essential-matrix estimator — IRLS with Huber/Cauchy reweighting,
   implicit-differentiated through the normal-equation fixed point (the
   M-002/004 IC-LK+DEQ trick), initialized from the RANSAC estimate, refined to
   convergence → pose → AUC on the SAME correspondences.
4. Report `pose_auc5_gain = AUC5_ours − AUC5_baseline` + per-pair delta
   distribution + a visual overlay (correspondences + epipolar lines,
   inliers/outliers, baseline-vs-ours side by side).

## Hard rules (host + integrity — do NOT re-pay old lessons)

- **SINGLE-PROCESS GPU ONLY.** No `torch.multiprocessing.spawn`, no CUDA-IPC
  tensor sharing — the WSL2 wall that killed M-006 and seq09 of M-009.
  LightGlue + the solver run in ONE process. Smoke-test single-process CUDA in
  preflight (iter 1) — see [[host_wsl2_no_cuda_ipc]].
- **Env is baseline.** `FROM blueberry-base:latest` (official torch+CUDA). No
  exotic CUDA kernels, no build-time GPU. LightGlue installs on stock wheels.
  Do NOT pip-install torch. See [[feedback-env-is-baseline]].
- **Tiny-first.** Prove match→baseline-pose→our-pose→AUC on ≤25 pairs BEFORE the
  full 1500. If a download is needed, use `tools/fetch_verified` (integrity-
  checked, turn-free) and the `pending_job`/`blocked` path — NEVER babysit a
  download. See [[feedback-acquisition-turn-free]].
- **Apples-to-apples or it's worthless.** Baseline and ours read the IDENTICAL
  correspondences/pairs/split. No re-matching per method, no cherry-picking, no
  baseline-nerfing. The gain must be a real comparison.
- **Differentiable_ok is a gate.** `torch.autograd.grad` must be finite
  end-to-end through the pose estimate on every fixture (the M-002/004
  discipline). If the solver isn't differentiable, it's not the lab's
  contribution.
- **Report the distribution, not just the mean.** A +0.01 mean that is one or
  two lucky pairs on 1500 is noise, not a win — show the per-pair delta spread.

## Known anchors (targets, not guarantees)

- SP+LG MegaDepth-1500 pose AUC@5 ≈ 38.4 (LightGlue paper) — that is the
  *baseline* level; the mission must add a positive delta ON TOP via the solver.
- NG-RANSAC (Brachmann & Rother, ICCV 2019) is the differentiable-robust-pose
  precedent — prior art that beating RANSAC on correspondences is achievable.

## Visual oracle

`runs/MEASURED-001/overlay.*` — per a few representative pairs: correspondences +
epipolar lines for baseline vs ours, inliers/outliers colored, with the per-pair
AUC delta. A human should be able to SEE the refinement tightening the geometry
(or honestly see that it didn't).

## Honest caveats to surface in postmortem

- MegaDepth-1500 AUC has run-to-run RANSAC stochasticity; fix RANSAC seed and
  report it, or average baseline over a few seeds so the gain isn't seed noise.
- Sim3/essential-matrix pose is up to scale; AUC uses angular error, which is
  scale-free — fine, but state it.
- A small positive gain is the realistic outcome; be honest about magnitude and
  whether it generalizes across the error thresholds (AUC@5/10/20), not just one.

## Iter log

- **iter 1 (queued → planning)** — Elaborated code_plan into a concrete file
  manifest (below). Base image `blueberry-base:latest` present; template
  Dockerfile present; sandbox `src/`+`tests/` empty. No code written yet.
- **iter 2 (planning → executing)** — Step 0 done: Dockerfile + docker-compose.yml
  + src/setup/preflight.py. **FROZEN matcher pin (persist):** cvg/LightGlue
  commit `eb42fee2d71449efb0aa5c10549752b5d75384d8` (fetched 2026-06-01;
  bundles SuperPoint), pinned identically in the Dockerfile ARG and the compose
  build arg — keep in sync. Build + preflight run NEXT turn.
- **iter 3 (executing → blocked, then auto-resume)** — Step-0 RUN (build +
  preflight) ran via the v3.1 blocked path (turn-free; budget stayed 18).
  **RESULT GREEN:** image `blueberry-m011-pose:latest` built; preflight_ok=true
  (torch 2.3.1 / RTX 3080 Laptop, single-proc CUDA finite, LightGlue+SuperPoint
  import, opencv 4.13.0 findEssentialMat/recoverPose, single-process invariant).
  Env gate PASSED — do NOT rebuild. Next: Step 1 (tiny MegaDepth subset).
- **iter 4 (executing → executing)** — Step 1 CODE: wrote `src/data/megadepth.py`
  (1 sandbox source file, v3-D). Deterministic loader: reads the canonical
  `megadepth_test_1500.txt` split, concatenates the five npz `pair_infos` in
  txt order, and for each pair computes GT relative pose `T_0to1 = T1 @ inv(T0)`
  + per-image 3x3 K. `--tiny`/`-n N` takes the FIRST N pairs (identical set for
  baseline + ours). `--download-info` fetches split+npz via fetch_verified
  (exact byte sizes); `acquire_images` is the deferred image fetch (blocked
  turn). Verify path checks rotation validity (det 1, orthonormal) + positive
  focal lengths and is image-free. Pinned the data-source facts above. Next
  executing turn: run `--download-info --tiny --json` (npz is ~1.2 MB, inline)
  to VERIFY poses+intrinsics load, then the image download via the blocked path.
- **iter 5 (executing → executing)** — Step 1 verify-load GREEN. Ran
  `megadepth.py --download-info --tiny --json` host-side (PYTHONUTF8=1, no
  Docker): fetch_verified pulled split txt + 5 npz at the exact pinned sizes;
  VERIFY OK (exit 0) — 25 tiny pairs, ALL GT poses valid (det 1, orthonormal),
  ALL K valid (positive focals). The integrity spine loads. NEXT turn is the
  dedicated image-acquisition BLOCKED turn (~1.5 GB Undistorted_SfM, scenes
  0015+0022); finalize the source there (LoFTR tar via gdown, or HF
  MegaDepth_v1 with the undistortion caveat), then Step 2 (frozen SP+LG).
- **iter 6 (executing → blocked)** — Step 1 image download LAUNCHED, turn-free.
  IMAGE SOURCE PINNED: canonical LoFTR `megadepth_test_1500.tar`, Google-Drive
  file id `12yKniNWebDHRTCwhBNJmxYMPgqYX3Nhv` (verified live = name + 597M) —
  the Undistorted_SfM frames the npz intrinsics belong to (apples-to-apples
  correct, no MegaDepth_v1 undistortion drift). Every curl-able alternative was
  rejected with evidence (HF MegaDepth_v1 = monolithic 12-48 GB parts;
  vctvct123 = `.exr` depth only; `megadepth_test_1500` HF repos gated 401), so
  `gdown` (Drive confirm-token) pip-installed at runtime. Detached via
  `src/setup/fetch_images.{cmd,py}`: `docker compose run` net-only, extract
  rewriting member paths so `Undistorted_SfM/...` sits at images_root (direct
  resolve), GATE on all 47 tiny-pair images resolving, write
  `runs/data/megadepth/images_done.flag` (STATUS=OK/FAIL) LAST. Confirmed
  running (PID alive, gdown streaming ~30 MB/s). pending_job parked; budget
  stays 16. Next (blocked → executing): read the flag — OK → Step 2; FAIL/
  timeout → planning + fallback source.
- **iter 7 (blocked → executing)** — Image download GREEN (images_done.flag
  STATUS=OK, tiny=47/47, extracted=806, tar=626411520 B); on-disk layout
  `images/Undistorted_SfM/{0015,0022}/images/*.jpg` → npz image_path resolves
  DIRECTLY. **Step 1 fully DONE.** Wrote `src/matching/frozen_matcher.py`
  (Step 2 code): frozen SP+LG (eval/no_grad, max_kpts=2048, cudnn-deterministic)
  caches per-pair correspondences to `runs/matches/pair_NNNNN.npz` (pts0,pts1,
  scores,K0,K1,T_0to1) + manifest.json — the IDENTICAL matches the baseline and
  ours both consume. NO resize (keypoints stay in the npz-K pixel frame).
  Coding-only turn; the Docker RUN producing the cache is next. Next: run
  `frozen_matcher.py --tiny --json` (assert MATCH OK = 25/25), then Step 3
  (cv2-RANSAC baseline + pose AUC on the cached matches).
- **iter 8 (executing → executing)** — Step 2 RUN GREEN. `docker compose run
  --rm -T vision-robotics python src/matching/frozen_matcher.py --tiny --json`
  → MATCH OK, 25/25 tiny pairs cached to `runs/matches/pair_NNNNN.npz` (+
  manifest.json), device=cuda (single-proc), n_matches 168–962. The
  apples-to-apples correspondence cache now exists on disk — baseline and ours
  both read it. **Step 2 fully DONE.** Next: Step 3 — `src/pose/baseline_ransac.py`
  (cv2.findEssentialMat(RANSAC, fixed seed)+recoverPose) + `src/metrics/pose_auc.py`
  (angular R/t error → AUC@5/10/20).
- **iter 9 (executing → executing)** — Step 3 CODE (2 sandbox files, v3-D):
  the shared SCORING metric + the EXTERNAL baseline, both reading the IDENTICAL
  frozen-matcher caches. `src/metrics/pose_auc.py`: geodesic R error + direction
  (angle) t error with the E 180-deg fold `min(e,180-e)`, per-pair error =
  `max(error_R, error_t)`, `pose_auc()` → AUC@5/10/20 in [0,1]; pure numpy (no
  RNG/torch, v3-C); FAILED poses score 180 deg so recall is over the FULL fixed
  set (no silent drops). `src/pose/baseline_ransac.py`: standard un-tuned
  `cv2.findEssentialMat(RANSAC)+recoverPose` in the SuperGlue/LoFTR normalized
  formulation (identity cam, thr=0.5px/mean-focal), cheirality pick over stacked
  Es; `cv2.setRNGSeed(seed)` before every fit for byte-stable AUC (seed reported)
  — the honest reference, NOT nerfed. **Metric convention pinned (use IDENTICALLY
  for ours in Step 4):** translation error is ANGULAR + 180-fold (E is
  up-to-scale & sign-ambiguous), pose error = max(R,t) deg, AUC thresholds
  (5,10,20). No Docker run this turn. Next: RUN baseline on tiny
  (`baseline_ransac.py --json`) to capture the AUC to beat, then Step 4
  (differentiable IRLS on the SAME caches).
- **iter 10 (executing → executing)** — Step 3 RUN GREEN. `baseline_ransac.py
  --json` on the 25 tiny pairs → **THE NUMBER TO BEAT (tiny): AUC@5=0.5921,
  AUC@10=0.7361, AUC@20=0.8647**; full per-pair JSON persisted to
  `runs/baseline_tiny.json` (banner-slice parse verified). **Step 3 fully DONE.**
  NOTE the tiny AUC@5 (~0.59) is far above the 1500 anchor (~0.384) because the
  first-25 pairs are the easy high-overlap bucket (0.1–0.3 / 0.3–0.5); the
  mission judges the GAIN (ours − baseline) on identical matches, not the
  absolute, and the full-1500 number will drop. Next: Step 4 — differentiable
  IRLS (Huber/Cauchy, implicit-diff, init from RANSAC) reads the IDENTICAL
  `runs/matches` caches, scored by the SAME `pose_auc` metric, differentiable_ok
  gate on the tiny set.
- **iter 14 (executing → planning)** — Step-4 RUN clean, Step-5 tiny gain check
  **NO-GO**: OURS AUC@5=0.1412 vs baseline 0.5921 → gain **−0.451** (−0.566/−0.645
  at 10/20). differentiable_ok=TRUE (25/25 grad-finite) — gradient gate is fine,
  POSE QUALITY collapsed. **ROOT CAUSE = solver-design defect (NOT an honest
  negative):** the forward IRLS loop discards the RANSAC seed after iter 1 —
  `E = _solve_E(A, D)` recomputes E from scratch as the smallest eigenvector of
  the FULL weighted 8-point normal matrix every iteration, so the
  "RANSAC-initialised refinement" is really an UNNORMALISED robust 8-point TLS
  estimator (no Hartley normalisation, essential constraint never enforced, not
  anchored to the seed) — structurally worse than RANSAC. Reverted → planning to
  redesign (next executing turn): (a) Hartley isotropic normalisation, (b) project
  E to the essential manifold each iter, (c) **KEEP-BEST on the robust Sampson
  cost vs the RANSAC-init E** so the returned pose never regresses below the seed
  and only improves where the soft reweighting tightens geometry. See the
  SOLVER-DESIGN TRAP below. Budget 9 → 8.
- **iter 11 (executing → executing)** — Step 4 CODE: wrote `src/pose/diff_irls.py`
  (1 sandbox file, v3-D) — the LAB CONTRIBUTION, the only new code on the science
  path. Differentiable robust IRLS essential-matrix estimator: robust (Huber/
  Cauchy) reweighting on the Sampson residual, init from the RANSAC pose
  (`E=[t]x R`), re-solve the weighted normal equations (smallest eigenvector of
  `A^T diag(omega/denom) A`) to convergence, recoverPose by cheirality. Reads the
  IDENTICAL `runs/matches` caches; scored by the SAME `metrics/pose_auc`. CPU
  float64 torch (deterministic `eigh`/`svd`, v3-C); single-process. **Implicit-diff
  design (persist):** forward IRLS to convergence under `no_grad`, then ONE
  differentiable weighted-normal-equation eigensolve with the robust weights
  FROZEN at the fixed point (the M-002/004 IRLS/MM implicit gradient — freeze the
  reweighting at the optimum, back-prop through the inner weighted LS). The
  `differentiable_ok` gate makes the pixels leaves and asserts `torch.autograd.grad`
  is finite pixel→normalised→A→M→E→(R,t) on every fixture. Compiles clean
  (`py_compile`). No Docker run this turn (code/run split). Next: RUN
  `diff_irls.py --json` on tiny → OUR AUC + differentiable_ok, then Step 5 gain
  vs baseline (0.5921 to beat). **Watch:** if `eigh` near-degeneracy yields a
  non-finite grad on some pair, add an eigenvalue-gap jitter to the readout
  before scaling to the full 1500.
- **iter 16 (executing → executing)** — Step-4 RUN clean, Step-5 tiny gain check
  **GO**: the iter-15 redesign held. OURS AUC@5=0.6023 vs baseline 0.5921 → gain
  **+0.0102** (+0.0051/+0.0026 at 10/20); differentiable_ok=TRUE (25/25). The
  keep-best + Hartley + manifold-projection redesign turned the iter-14 −0.451
  collapse into a small honest positive. **DISTRIBUTION (carry forward):**
  n_used_seed=22 — only **3 of 25 pairs** (idx 1,5,6) refine beyond the RANSAC
  seed; the other 22 keep-best back to the seed (so ours == baseline pose there).
  The gain is real but THIN and concentrated on the easy 0022_0.1_0.3 bucket — on
  the full 1500 it may shrink or vanish. A non-negative tiny gain is the only gate
  to scale and it's met. Persisted runs/ours_tiny.json. Next: write the
  deterministic oracle `tests/eval_pose_auc.py` (the verification_command), sanity
  it tiny, then run FULL MegaDepth-1500 → runs/MEASURED-001/metrics.json. Budget
  7 → 6.
- **iter 17 (executing → executing)** — Step-6 lead-in CODE: wrote
  `tests/eval_pose_auc.py` (1 sandbox file, v3-D) — THE ORACLE
  (verification_command). Reads the cached frozen matches (no re-matching), runs
  the cv2-RANSAC baseline + our diff-IRLS on IDENTICAL caches scored by the same
  `pose_auc`, emits AUC@5/10/20 for both + signed gains + the per-pair pose-error
  delta DISTRIBUTION (median/p10/p90/better-worse-equal + every row) +
  differentiable_ok. PRIMARY `pose_auc5_gain_vs_ransac_baseline = AUC5_ours −
  AUC5_baseline`, `target.met = primary ≥ +0.01`, exit code mirrors it;
  `secondary_metrics` named exactly per spec. v3-C: no own RNG, one reported
  seed, CPU float64; `--out` writes PURE json (dodges the CUDA stdout banner);
  `is_full_split = n_pairs==1500` self-labels tiny sanity runs as PARTIAL.
  py_compile clean; no Docker run (code/run split). Next: sanity the oracle on
  the 25 tiny matches (must reproduce 0.5921 / 0.6023 / +0.0102), then drive the
  FULL 1500 (matcher + oracle → runs/MEASURED-001/metrics.json) — the heavy GPU
  matching is a candidate for the turn-free blocked path. Budget 6 → 5.

## MegaDepth-1500 data sources (PINNED — confirmed live 2026-06-01)

The benchmark is defined by LoFTR's split file, NOT a single opaque tarball.
Two pieces, split by size/reliability (see `src/data/megadepth.py`):

- **scene_info = pair list + GT poses + intrinsics** (~1.2 MB, ROCK-SOLID):
  five npz over scenes 0015+0022, listed by
  `assets/megadepth_test_1500_scene_info/megadepth_test_1500.txt`
  (order: `0022_0.1_0.3 0015_0.1_0.3 0015_0.3_0.5 0022_0.3_0.5 0022_0.5_0.7`;
  concatenated `pair_infos` == 1500 pairs). Fetched from
  `raw.githubusercontent.com/zju3dv/LoFTR/master/assets/megadepth_test_1500_scene_info/`
  via `tools/fetch_verified` with EXACT byte sizes (0015*=231253, 0022*=272610,
  txt=64). This carries everything Step 1 must "verify loads" — poses +
  intrinsics — so `--download-info` + verify needs NO images and NO Docker.
  **npz schema**: parallel arrays `image_paths/intrinsics(3x3)/poses(4x4
  world->cam)/depth_paths` indexed by image id; `pair_infos[k] =
  ((idx0,idx1), overlap, central_matches)`. GT relative pose
  `T_0to1 = poses[idx1] @ inv(poses[idx0])` (cam0->cam1); translation is
  up-to-scale so pose AUC uses the ANGULAR R+t error.
- **images** (~1.5 GB, the heavy/deferred piece): the D2-Net Undistorted_SfM
  frames for 0015+0022 that the intrinsics were calibrated on. Pixels are NOT
  needed to verify poses/intrinsics, so image download is the dedicated
  blocked/`pending_job` turn — NEVER a research turn. Source options to
  finalize there: (A) official LoFTR `megadepth_test_1500.tar` (internally
  consistent, but Google-Drive -> needs a confirm-token/gdown fetch, plain curl
  hits the scan interstitial); (B) MegaDepth_v1 per-scene (HF
  `vctvct123/Megadepth` has 0015/ + 0022/ trees, curl-able) — but MegaDepth_v1
  undistortion differs subtly from Undistorted_SfM, a real apples-to-apples
  caveat to EYEBALL on the tiny epipolar overlay before trusting any AUC gain.
  `resolve_image()` is basename-robust so either layout loads.

## SOLVER-DESIGN TRAP (iter 14 — re-paying this is forbidden)

A "refinement initialised from RANSAC" must STAY in the RANSAC basin. The iter-11
solver recomputed E globally as the smallest eigenvector of the weighted 8-point
normal matrix every IRLS iteration, which THREW AWAY the RANSAC seed after iter 1
and collapsed AUC@5 from 0.59 to 0.14. Lessons that must hold for any redesign:
- The seed must ANCHOR the estimate (keep-best on the robust cost, a prior/damping
  pull toward E_init, or local Gauss-Newton on the pose manifold) — a refinement
  may never return a pose worse than its own initialisation.
- The 8-point linear fit needs Hartley isotropic normalisation; raw normalised-
  camera coords are badly conditioned.
- Enforce the essential-manifold constraint (SVD singular values → (1,1,0)) on E
  before decomposition; a general 3×3 from the eigenvector is not an essential
  matrix.
- A large negative gain from a RANSAC-seeded refiner is a CODE BUG, not an honest
  scientific negative — do not report it as a Rung-3 result.

## HOST TRAPS discovered (persist — re-paying these is forbidden)

- **Detached host jobs use a PURE-ASCII `.cmd`.** This console is cp949
  (Korean Windows); `cmd.exe` parses `.cmd` bytes in that codepage, so any
  non-ASCII (em-dash `—`, smart quotes, fancy arrows) corrupts parsing →
  `exit 255`, `'X' is not recognized`, `was unexpected at this time`, and the
  detached process dies instantly writing nothing. Keep runners ASCII-only,
  no BOM, and prefer `goto` over parenthesized `if (...)` blocks that contain
  redirections. Launch detached via `Start-Process cmd.exe /c <bat>
  -WindowStyle Hidden -PassThru` so the OS owns it across the claude turn
  (foreground host jobs are killed by the 720s idle watchdog). The runner is
  `src/setup/build_and_preflight.cmd`; its `env_done.flag` is the done_check
  sentinel (written LAST in every terminal case). See [[host_wsl2_no_cuda_ipc]],
  [[gotcha_powershell_json_bom]].
- **The container entrypoint prints a CUDA banner to stdout.** `docker compose
  run python … > out.json` produces banner-then-JSON, so `preflight.json` (and
  later the `eval_pose_auc.py --json` ORACLE output) is NOT pure JSON. Every
  parser MUST slice from the first `{` (e.g. `json.loads(text[text.index("{"):])`)
  or the oracle will choke. This is a determinism-relevant detail for v3-C —
  the oracle's `--json` must be sliced, not `json.loads`'d raw.

## Elaborated file manifest (target tree — built one step / ≤3 files per turn)

```
M-011/
  Dockerfile               # Step 0: FROM blueberry-base:latest + pinned LightGlue
  docker-compose.yml       # Step 0: single-process; runtime GPU only (NO build.gpus)
  src/
    setup/preflight.py     # Step 0: single-proc CUDA smoke + import SP+LG, assert no spawn
    data/megadepth.py      # Step 1: pair list + imgs + K + GT rel-pose; --tiny/--limit N
    matching/frozen_matcher.py  # Step 2: frozen SP+LG -> cache matches/<pair>.npz
    pose/baseline_ransac.py     # Step 3: cv2.findEssentialMat(RANSAC,seed)+recoverPose
    metrics/pose_auc.py         # Step 3: angular R/t err -> AUC@5/10/20 over CDF
    pose/diff_irls.py           # Step 4: differentiable IRLS Huber/Cauchy, implicit-diff
    viz/overlay.py              # Step 7: correspondence + epipolar overlay, base vs ours
  tests/
    eval_pose_auc.py       # Steps 5-6: ORACLE (verification_command); both paths, same matches
  runs/
    MEASURED-001/metrics.json   # Step 6
    MEASURED-001/overlay.*      # Step 7
```

Step→files mapping (enforces v3-D ≤3 files/executing-turn):
- Step 0 env+preflight: Dockerfile, docker-compose.yml, src/setup/preflight.py
- Step 1 data: src/data/megadepth.py (+ tiny pair list); download via pending_job if needed
- Step 2 matcher: src/matching/frozen_matcher.py
- Step 3 baseline: src/pose/baseline_ransac.py, src/metrics/pose_auc.py
- Step 4 lab solver: src/pose/diff_irls.py
- Step 5 tiny gain: tests/eval_pose_auc.py (oracle wiring) + tiny run
- Step 6 full eval: oracle run -> runs/MEASURED-001/metrics.json
- Step 7 visual: src/viz/overlay.py -> runs/MEASURED-001/overlay.*, wrap artifact
- Step 8 postmortem: POSTMORTEM.md, lab/missions/M-011-postmortem.md
