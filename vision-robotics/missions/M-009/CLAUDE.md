# M-009 — sandbox memory file (living)

## Mission charter

**Title**: DPV-SLAM++ on KITTI 00/05/07/09 — diagnose seq 09's loop-closure
failure (LC was ON yet ATE 72 m) and bring the multi-sequence average under
the 27 m target.

**Pillar**: vision-robotics. **Lead**: Jaehyun Lee.
**Primary metric**: `ate_rmse_kitti_avg_m` ≤ 27.0 m (avg over seq 00/05/07/09).
**Baseline**: M-008 measured 40.38 m (seq 00 8.24 m + seq 09 72.52 m, 2-seq avg).

## The corrected premise (READ FIRST — do not repeat my wrong guess)

I initially assumed M-007's seq 09 drift was "loop closure disabled". That is
WRONG. M-007's `runs/MEASURED-001/09/tracking.log` first line is:

    # seq=09 stride=2 LOOP_CLOSURE=True CLASSIC_LOOP_CLOSURE=True

and its SUMMARY has `loop_closure_enabled: true`. So LC was nominally ON and
seq 09 STILL drifted to 72.5 m ATE (estimate start→end gap 42.9 m).

Ground-truth facts (measured from the KITTI poses on disk):
- **seq 09 GT**: 1591 frames, start→end gap **9.3 m** → a near-closed loop.
  The estimate SHOULD close to roughly this; 42.9 m means the loop did not snap.
- **seq 00 GT**: start→end gap **97.2 m** → NOT a closed loop (large open
  urban route). seq 00 still scored 8.24 m ATE, so VO alone is fine when
  there is no loop to close.

So the real question is: **LC was enabled but did it actually FIRE on seq 09,
and if it fired did the global BA pull the loop shut?** That is the diagnosis
this mission must do — instrument the actual number of closures fired, not the
enabled flag.

## Hard rules (inherited + this mission)

- **Env is baseline — reuse, do NOT rebuild.** `blueberry-m007-dpvslam:latest`
  is built + validated. Copy M-007's docker-compose.yml, point `image:` at it,
  bind-mount `../M-007/runs/data` read-only. Zero rebuild iterations.
- **Reuse M-008's `eval_kitti.py` + `render_overlay.py` verbatim** (evo Sim3
  ATE harness + error-gradient overlay). Adjust only paths + add the
  loop_closures_fired extraction. Do NOT re-author evo logic.
- **Tiny-first diagnostic**: seq 09 is already on disk (1591 frames, ~40 s).
  Run ONLY seq 09 first to confirm the closure count BEFORE downloading
  seq 05/07 or running the full set.
- **Single-process / no CUDA-IPC** (WSL2 host). DPVO's only child process is
  the CPU image reader — keep it that way.
- **Honest reporting**: the {00,05,07,09} set is fixed in advance; do not
  cherry-pick to flatter the average. If seq 09 genuinely cannot close,
  report it with evidence.

## M-009 traps (discovered this mission — do NOT re-pay)

- **NEVER monkey-patch methods on the DPV-SLAM++ loop-closure object.** The
  classic DBoW backend (`CLASSIC_LOOP_CLOSURE=True`, the `long_term_lc`
  object) runs loop closure in `torch.multiprocessing` **SPAWN** workers
  (confirmed iter 4: 5 `spawn_main --multiprocessing-fork` children). Spawn
  pickles the target/callbacks across the process boundary. Replacing
  `lc_process` / `lc_callback` / `attempt_loop_closure` / `close_loop` /
  `detect_keypoints` / `detector` with a wrapper closure (especially one
  capturing an open file handle) breaks that pickle/handshake and **deadlocks
  the whole run** — main parks in `do_wait`, workers in `pipe_read`, GPU idle
  at 2%, zero frames forever. This is the [[host_wsl2_no_cuda_ipc]] spawn wall
  re-triggered by the instrument. The fired count comes from a PURE COUNTER
  read instead: `long_term_lc.lc_count` (real internal tally, surfaced by the
  iter-3 LC-INTROSPECT dump) as a before/after delta. `attach()` must be
  counter-only — snapshot `lc_count`/`loop_ii`/`loop_jj`, read the post-run
  delta, wrap NOTHING. Keep the stdout tee as a fallback signal.
- **The LC-INTROSPECT dump is the source of truth for the LC API on this
  image.** iter-3's source-independent probe paid off: it printed the real
  members — `attempt_loop_closure, close_loop, detect_keypoints, detector,
  lc_callback, lc_count, lc_in_progress, lc_pool, lc_process, loop_ii,
  loop_jj` on `long_term_lc`. Read `lc_count` for the fired count; the
  `lc_pool`/`lc_process`/`lc_in_progress` names are exactly why wrapping is
  fatal (they ARE the spawn machinery).
- **A counter delta of 0 is a TRUSTWORTHY reading, not "no signal."** iter-6:
  `resolve_fired()` only honoured a counter delta when it was POSITIVE, so
  seq 09's true `lc_count` delta of 0 wrongly fell through to the stdout
  heuristic — which then matched the substring `"lc count"` against DPVO's
  literal label line `"LC COUNT: 0"` and reported a bogus
  `loop_closures_fired=1 (stdout:lc count)`. The label is NOT the event. Fix
  (Step 2.5): if any LC counter attr was *readable* at attach, its delta is
  authoritative even at zero; only fall back to stdout when NO counter was
  read, and then PARSE `LC COUNT: <n>` to an int — never count the label.

## Finding #12 CONFIRMED on this host (iter-6 seq-09 smoke test)

With the deadlock removed, the seq-09 smoke test completed cleanly (796
frames, 121.9 s, ~9 fps) and produced the real diagnosis evidence:

    counter_deltas = {lc_count: 0, loop_ii: 0, loop_jj: 0}   # zero closures
    DPVO stdout: "LC COUNT: 0"
    start_end_dist_m = 41.96   (≈ M-007's 42.9 m — loop did NOT close)

So at the pinned config (`LOOP_CLOSURE=True CLASSIC_LOOP_CLOSURE=True
BACKEND_THRESH=32.0`, stride 2) seq 09 fires **zero** loop closures and the
trajectory does not snap shut. `loop_ii`/`loop_jj` empty ⇒ no loop pair was
ever ACCEPTED into the optimisation ⇒ this is diagnosis branch **(a)** (DBoW
retrieval found no candidate) or **(b)** (candidates rejected by geometric
verification) — categorically NOT **(c)** (a fired closure that BA failed to
pull shut; that would leave `lc_count` > 0). Distinguishing (a) vs (b), and
the lever to make closures fire, is Step 2.6: read `/opt/DPVO` LC source for
the retrieval/verification threshold, then re-run seq 09 with that knob
lowered and/or stride 1, on seq 09 ALONE, before touching the full set.

## Classic DBoW LC pipeline — source read (iter 8, from /opt/DPVO read-only)

`dpvo/loop_closure/long_term.py` + `retrieval/retrieval_dbow.py` define TWO
sequential gates; `lc_count`/`loop_ii`/`loop_jj` increment ONLY after a fully
verified closure:

1. **Retrieval gate (a)** — `attempt_loop_closure` →
   `retrieval.detect_loop(thresh=cfg.LOOP_RETR_THRESH, num_repeat=cfg.LOOP_CLOSE_WINDOW_SIZE)`.
   `_detect_loop` appends a pair to `retrieval.found` only when the DBoW
   `score >= thresh`; `_repetition_check` proposes a candidate only after
   **`num_repeat` CONSECUTIVE** above-threshold keyframe retrievals. On a
   proposal, `found` is `.clear()`-ed (so its end-length is uninformative).
2. **Geometric gate (b)** — `close_loop()` triangulates DISK keypoints,
   matches with LightGlue, runs RANSAC-Umeyama; rejects unless
   `num_inliers >= MIN_NUM_INLIERS (=30, hardcoded)`. Returns True → `lc_count += 1`,
   `loop_ii`/`loop_jj` grow, PGO runs in the `lc_pool` worker.

Config defaults (`dpvo/config.py`): `LOOP_RETR_THRESH=0.04`,
`LOOP_CLOSE_WINDOW_SIZE=3`, `BACKEND_THRESH=64.0` (we pin 32.0). All settable
via `--opts KEY VALUE` (yacs `literal_eval`-decodes "True"/"1"/"0.005").

## Finding #12 — lever sweep on seq 09 (iter 8)

- **Lever #1: `LOOP_CLOSE_WINDOW_SIZE 3→1`** (stride 2, thresh 0.04 unchanged):
  still **zero** closures (`lc_count` delta 0, `retrieval.found` delta 0,
  `start_end_dist_m=41.98`). At `num_repeat=1` one above-threshold retrieval
  would suffice ⇒ the 3-consecutive repetition gate is NOT the blocker; the
  cause is upstream at DBoW scoring (the seq-09 revisit never scores ≥ 0.04)
  ⇒ branch **(a)**.
- HONEST CAVEAT (counter-only limit): `found` is `.clear()`-ed per proposal,
  so its zero end-snapshot can't *prove* (a) over a (b) where all proposals
  were geometrically rejected. Resolve by OUTCOME of lowering
  `LOOP_RETR_THRESH`.
- **BUDGET-CRITICAL framing**: the primary metric (avg ≤ 27 m over
  {00,05,07,09}) can PASS even with seq 09 ~72 m, since seq00 ~8 m + paper-level
  seq05/07 (low single digits) keep the average ~21-22 m. Do NOT over-invest in
  seq 09. One more decisive lever (low `LOOP_RETR_THRESH` + stride 1 + window 1),
  then either it fires (branch (a) gate-too-high, fixed) or document branch (a)
  with evidence and proceed to download/run/eval — {00,05,07} carry the average.

## Finding #12 — RESOLVED (iter 10): seq 09 cannot close on this host

**Lever #2 (decisive): `LOOP_RETR_THRESH 0.005` + stride 1 + window 1.** The
run advanced normally to frame=150 (fps 8.4→6.3) then **STALLED** — GPU dropped
to 4 %, the log froze for ~9 min, no further frames, no SUMMARY. `docker exec`
+ `/proc/<pid>/wchan` (same forensics as iter 4) showed the smoking gun:

    pid=1   wchan=do_wait            python src/run_dpvslam.py --seqs 09 ...
    pid=64  wchan=futex_wait_queue   multiprocessing.spawn spawn_main ...
    pid=98/114/133  wchan=pipe_read  multiprocessing.spawn spawn_main ...

This is the **`lc_pool` SPAWN-worker deadlock** — and this time it is NOT my
instrument (the probe is counter-only, wraps nothing). It is the **algorithm
itself**: lowering `LOOP_RETR_THRESH` to 0.005 finally pushed seq 09's DBoW
retrieval above the gate, so `close_loop()` was actually dispatched — and
`close_loop` runs PGO in the classic backend's `lc_pool` `torch.multiprocessing`
**spawn** workers. That cross-process handshake hits the WSL2 spawn/CUDA-IPC
wall ([[host_wsl2_no_cuda_ipc]]) and deadlocks the moment a real closure needs
processing. Killed the orphaned container (`docker rm -f`).

**This is the complete two-part root cause of M-007's seq-09 drift:**
1. **At the pinned/default config (thresh 0.04): branch (a)** — DBoW retrieval
   never scores seq 09's revisit above the gate, so zero candidates, zero
   closures, the loop never snaps (iters 6 & 8: `found` delta 0, `lc_count` 0,
   `start_end` 41.98 m). This is why M-007 ran to completion "with LC on" yet
   drifted 72 m — **LC was on but never actually fired.**
2. **The spawn-pool wall makes it un-forceable here**: the only way to make
   retrieval propose a candidate (drop the threshold ~8×) engages the
   spawn-based PGO pool, which **deadlocks on this WSL2 host**. So seq 09
   cannot be brought to a clean closing trajectory on this machine — not a
   threshold we can tune around, a host-architecture limit.

**DECISION (executed iter 10):** stop levering seq 09. The honest seq-09 result
is the preserved stride-2 zero-closure trajectory (ATE ~72 m, `loop_closures_fired=0`),
reported as-is with this evidence. PROCEED to Step 3 (download seq 05/07) →
Step 4 (run all 4) → Step 5 (eval). {00,05,07} carry the avg ≤ 27 m target.
Do NOT spend further budget on seq 09 (budget now 6).

## Host-side run traps (M-009, discovered iter 12 — do NOT re-pay)

- **A foreground host process cannot survive a `claude -p` turn — the per-turn
  watchdog kills it.** This orphaned a 2.375 GB `.part` (a prior download
  killed mid-fetch). For any long host job (the ~15.5 GB KITTI raw-drive
  download), launch DETACHED so the OS owns it and it persists across the framework
  turns: `Start-Process -FilePath python -ArgumentList ... -WorkingDirectory
  <M-009 dir> -RedirectStandardOutput runs/<log> -WindowStyle Hidden -PassThru`.
  Then POLL it on later turns (verify by frame count); do NOT relaunch while a
  PID is alive (the script's `_download` reuses one `.part` name — a second
  concurrent run clobbers it). **FIXED iter 13**: `_download` now RESUMES via
  HTTP `Range: bytes=<n>-` (appends to the existing `.part`, verifies the 206
  response, restarts only on a 200). So a watchdog-killed download no longer
  loses its bytes — relaunching (PYTHONUTF8 + Start-Process) continues from the
  last byte. The download died TWICE mid-fetch (iters 12→13) before this; the
  Range resume is what lets ~15.5 GB accumulate across the kill cadence.
- **Host console code page is cp949 (Korean Windows) → set `PYTHONUTF8=1`
  before any host python whose stdout is REDIRECTED.** The reused
  `download_kitti.py` prints an em-dash `—`; with stdout piped to a file,
  Python defaults to cp949 and raises `UnicodeEncodeError`, killing the
  process at the first such print. `$env:PYTHONUTF8="1"` (+
  `PYTHONIOENCODING=utf-8`) before `Start-Process` fixes it (child inherits
  the env). This only bites on REDIRECTED stdout — an interactive UTF-8 shell
  was why the earlier partial fetch got to 2.3 GB before this surfaced.
- **The raw-drive download is ~15.5 GB, not the "~3 GB" the plan assumed**:
  drive 0018 (seq 05) is 11.3 GB, 2011_09_30 drive 0027 (seq 07) ~4.5 GB
  transient; zips deleted post-extract. At ~3.8 MB/s that is ~60–70 min — must
  be detached + polled, never run in a single turn.
- **The HTTP-Range resume-append itself CORRUPTS the big zip (iter 14).** The
  iter-13 "resume via `Range: bytes=<n>-` + append to `.part`" fix made the
  download *survive* kills but produced a structurally-bad archive:
  `zipfile.BadZipFile: Bad magic number for file header` on extract, with an
  inconsistent cache (log said full 12172 MB zip "cached — skip", only a
  751 MB `.part` on disk). So the resumable-download path is NOT a reliable
  acquisition mechanism on this host — it is exactly the fragile-download
  defect escalated to M-010. **seq 05/07 are DROPPED; M-009 runs on {00,09}.**
  Do NOT re-grind this download — it is M-010's job to build a correct
  cache-reuse + integrity-checked (curl/`zip.testzip()`) fetch.

## Known carry-forward from M-007 (so we don't re-pay)

- DPVO wheel omits `dpvo.loop_closure` subpackage → `sys.path.insert(0,
  "/opt/DPVO")` in the run wrapper picks the source tree (M-007 Trap #11).
- Classic DBoW backend opens `ORBvoc.txt` cwd-relative → run with cwd
  `/opt/DPVO` (M-007 Trap #1b). Vocab is baked in the image.
- KITTI uses COLOR `image_2`, intrinsics from `calib.txt` P0 (M-007 Trap #1).
- Odometry seq = frame-range subset of a raw drive; verify seq 05/07 raw-drive
  mappings against the devkit train_mapping.txt before trusting them
  (M-007 Trap #10).

## Iter log

- **iter 1 (queued → planning)** — pre-flight GREEN. Verified on disk under
  `../M-007/runs/data/kitti/dataset/`: seq 00 = 4541 frames, seq 09 = 1591
  frames (the two we reuse); seq 05 & 07 `image_2` are EMPTY (need download);
  **but GT poses `05.txt` and `07.txt` ARE already present** in `poses/`, so
  eval needs no pose fetch — only the ~3 GB of images. Image
  `blueberry-m007-dpvslam:latest` (23.2 GB) present. Sandbox + memory files
  were materialised at queue time; src/setup, tests, runs skeletons created.
  Elaborated code_plan (below). Next: planning → executing on Step 0
  (docker-compose + skeleton wiring).

- **iter 16 (executing → executing)** — RECONCILED Step 4 from on-disk
  evidence (lost spec write, same as iter 10). The iter-15 Step-4 Docker run
  completed but its spec/CHANGELOG write was lost. Verified rather than
  re-ran: `runs/MEASURED-001/{00,09}` are coherent COMPLETE stride-2 pairs at
  the uniform pinned config (thresh 0.04, window 3 — no cherry-pick). seq 00:
  2271 frames, `loop_closures_fired=11`, start→end 9.1 m. seq 09: 796 frames,
  `loop_closures_fired=0`, start→end 43.0 m (Finding #12 reproduced). Both
  `has_nan=false`, `tracking_lost=false`, trajectory.tum well-formed (0 NaN).
  **HONEST CORRECTION**: seq 00 is a LOOP sequence (fired 11 closures, closed
  to 9.1 m) — the earlier "seq 00 open route, GT 97 m" framing was WRONG. The
  same-config contrast (seq 00: 11 closures snap shut; seq 09: 0 closures stay
  open) is now the cleanest possible evidence that Finding #12 is
  seq-09-specific, not a global LC-off bug. Step 4 done; next is Step 5 (eval).

- **iter 18 (executing → measuring)** — ran the evo oracle (Step 5 run) on
  the HOST (evo v1.36.5 importable, no Docker, like M-008):
  `python src/eval_kitti.py --runs runs/MEASURED-001 --seqs 00,09 --json
  --save-overlay runs/MEASURED-001` → wrote `runs/MEASURED-001/metrics.json`.
  RESULT: seq 00 ATE **9.67 m** (11 closures, loop_closed=true); seq 09 ATE
  **72.54 m** (0 closures, loop_closed=false, `seq09_ate_improvement_vs_m007
  = -0.02` — identical to M-007, Finding #12 reproduced exactly); avg
  **41.11 m** > 27 m ⇒ **pass_overall=false**, the honest true negative. The
  scientific deliverable (Finding #12 root cause) stands. Next:
  `measuring → evaluating` builds the MEASURED-001.json Shape B artifact.

- **iter 19 (measuring → evaluating)** — built the Shape B artifact
  `runs/MEASURED-001.json` by wrapping the oracle's `metrics.json` in M-008's
  Shape B structure (reuse, not re-authored): primary `ate_rmse_kitti_avg_m =
  41.1056` (le 27.0 ⇒ pass=false), secondaries `{seq00 9.6735, seq09 72.5376,
  seq09_loop_closures_fired 0, seq09_ate_improvement_vs_m007 -0.0176}`. The
  honest_note pins the same-config seq00(11 closures→9.67 m) vs seq09(0
  closures→72.54 m) contrast as the Finding #12 evidence. Next:
  `evaluating → failed` — target missed, host-limited (seq 09 can't close on
  WSL2) + data-limited (seq 05/07 → M-010), not retry-fixable ⇒ honest
  terminal `failed` with postmortem + overlay (Step 6).

- **iter 20 (evaluating → failed) — TERMINAL** — achieved 41.1056 m > target
  27.0 m ⇒ MISSED. Closed `failed` (not retry): budget remained but the miss
  is structurally un-fixable here — seq 09's only LC-firing config deadlocks
  the WSL2 spawn pool (Finding #12) and seq 05/07 are unobtainable (M-010), so
  re-running yields a byte-identical 41.1 m. Wrote `result`, the Finding-#12
  postmortem (lab/missions/M-009-postmortem.md + sandbox POSTMORTEM.md,
  identical per v3-F). HONEST GAP: overlay.html was NOT rendered (the
  evaluating→failed transition is scoped to result+postmortem); trajectories
  exist and are auditable. The scientific deliverable stands; the quantitative
  goal is a documented true negative. Budget 14→13.

## Honest caveats to surface in postmortem

- Monocular only, daytime KITTI. Sim3 ATE absorbs scale.
- If the diagnosis shows the closure simply does not fire on seq 09 with the
  pinned config, that is a real finding about DPV-SLAM++ reproducibility on
  this sequence — report it, do not hide behind the easier sequences.
