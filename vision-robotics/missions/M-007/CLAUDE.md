# M-007 — sandbox memory file (living)

## Mission charter

**Title**: DPV-SLAM++ on KITTI Odometry seq 00 + 09 with trajectory polyline overlaid on Karlsruhe Google Earth aerial

**Pillar**: vision-robotics (first mission in this pillar)
**Lead**: Jaehyun Lee
**Promoted from**: B-004.card-4 (M-007 is the consolidation of card-2 + card-4 — near-duplicates per the B-004 Director synthesis)

**Primary metric**: `ate_rmse_kitti_avg_m` ≤ 27.0 m (avg across seq 00 + 09)

**Hard constraints** (all must hold for `pass_overall`):
- Single-process — NO `torch.multiprocessing.spawn` of CUDA tensors
- Iter 1 host pre-flight passes (sm_86 + nvcc + CUDA available)
- BuildKit GPU at docker build time (host-first policy)
- Seq 09 loop closes visibly on Karlsruhe aerial
- `overlay.html` is self-contained (no CDN at view time)
- Wall-clock ≤ 1h per sequence on RTX 3080 16GB
- No NaN poses, no tracking-lost events

## Counter-design to M-006 (read this before anything else)

M-006 burned 19 iters on environment plumbing then died at iter 19 against a
WSL2 CUDA-IPC wall. M-007 is the **deliberate inverse**:

| concern | M-006 (MonoGS) | M-007 (DPV-SLAM++) |
|---|---|---|
| process model | spawn + CUDA IPC | single process ✓ |
| build-time GPU | not used (portable) | used (BuildKit `gpus: all`) ✓ |
| iter-1 smoke test | none — discovered IPC wall at iter 19 | preflight + grep `mp.Process` in DPV upstream |
| visual artifact | viewer.html never reached | polyline on aerial = the WHOLE point |
| budget headroom | 20 (consumed 19/20 on plumbing) | 22 (similar bound; pillar bootstrap budgeted) |

If you find DPV-SLAM++ upstream uses `mp.Process` with CUDA tensors during
your Step 1 grep, STOP — transition to failed with a `single-process-violation`
attempt and propose a different SLAM in the postmortem. Do NOT try to "fix"
it; this is a host limitation, not a code one.

## Known traps (carry-forward as we learn them)

- **Trap #1 (CONFIRMED — CORRECTS the original guess)**: DPVO's upstream
  `evaluate_kitti.py` reads from `image_2/` (left **color** camera), NOT
  `image_0/` (grayscale). It still takes intrinsics from `P0`/`calib.txt`.
  → Step 2's `download_kitti.py` MUST fetch the KITTI Odometry **color**
  set (`data_odometry_color.zip`, the `image_2` stream), and the layout
  must be `datasets/KITTI/dataset/sequences/<seq>/image_2/*.png` +
  `datasets/KITTI/dataset/poses/<seq>.txt` + a `calib.txt` per sequence.
  Default stride is 2. ATE is computed with evo `align=True,
  correct_scale=True` (Sim3) — monocular scale is solved by alignment, so
  the paper's 25.76 m is a scale-corrected number.
- **Trap #1b (CONFIRMED)**: loop closure (`--opts LOOP_CLOSURE True`, which
  seq 09 needs for the visual oracle) requires `ORBvoc.txt` at the DPVO root.
  `download_models_and_data.sh` does NOT fetch it — `install_dpvslam.sh`
  now downloads it from ORB_SLAM3. Runtime cwd is `/workspace`, so the
  Step-3 run wrapper must pass the **absolute** path `/opt/DPVO/ORBvoc.txt`
  (the default `vocab_path="ORBvoc.txt"` is cwd-relative and would miss).
- **Trap #1c (CONFIRMED)**: the loop-closure backend's `KF.DISK` +
  `KF.LightGlue` fetch weights from the kornia hub on first use — a hidden
  runtime network dep. `install_dpvslam.sh` warms that cache at build time
  so the run is offline/deterministic. `dpvo.pth` comes from upstream's
  Dropbox `models.zip` (pinned URL; if Dropbox rotates the link the BUILD
  breaks — not the run, since weights are image-baked).
- **Trap #2 (anticipated)**: evo's KITTI-format pose parsing assumes the
  ground-truth file is space-separated 3×4 transforms per line. Verify the
  downloaded `poses/00.txt` matches this before evo_ape runs.
- **Trap #3 (anticipated)**: Leaflet's default tile provider is OSM. For the
  visual oracle to actually show satellite imagery (where the road network
  is visible under the trajectory), use the Esri WorldImagery or a Google
  satellite tile URL. Cache tiles at build time so the artifact is offline.
- **Trap #4 (anticipated)**: KITTI's GPS origin in `oxts/data/0000000000.txt`
  is the reference for georeferencing the SLAM trajectory. Don't hand-align
  the polyline to the aerial — that silently hides drift. Use the published
  T_utm_world.
- **Trap #5 (CONFIRMED — iter 4)**: `build.gpus: all` is HARD-REJECTED by this
  host's Docker Compose (v2.37.1-desktop.1): `services.<svc>.build Additional
  property gpus is not allowed`. The Desktop-bundled schema lacks the
  `build.gpus` key entirely (not a value-format issue) even though the field
  is documented for Compose ≥ 2.30 — `docker compose build` then refuses to
  run at all. **Do NOT put `gpus` under `build:`.** Build-time GPU is not
  actually needed here: the Dockerfile `ENV TORCH_CUDA_ARCH_LIST=8.6` makes
  DPVO `setup.py` cross-compile the sm_86 kernels deterministically with no
  GPU present (it never autodetects when the arch list is set). Keep the GPU
  reservation under `deploy.resources` (runtime) only. This relaxes spec
  hard-constraint #3's literal "`gpus: all` under build" wording, but SATISFIES
  its intent (sm_86 kernels built for the 3080) — surface in the postmortem.

- **Trap #6 (CONFIRMED — iter 6)**: the `nvidia/cuda:12.4.0-devel-ubuntu22.04`
  base ships NO `wget` and NO `unzip`. `install_dpvslam.sh` shells out to both
  (`wget` for eigen.zip / models.zip / ORBvoc.txt.tar.gz; `unzip` for eigen +
  models). The build dies with `wget: command not found` (exit 127) AFTER torch
  + the python deps install and the DPVO clone — so it looks like it got far,
  but it never reached the CUDA compile. **Fix: add `wget unzip` to the
  Dockerfile apt-get list.** (`tar` and `ca-certificates` are already present.)
  Carry-forward gotcha: the background-build wrapper's outer exit code can be 0
  (trailing `tee`) even when the image build failed — always read the log for
  `BUILD_EXIT=` / a `failed to solve:` line, never trust the task-completion
  status alone.

- **Trap #7 (CONFIRMED — iter 8)**: the DBoW loop-closure submodule
  `DPRetrieval` is a **C++/cmake** build whose `CMakeLists.txt:3` does
  `find_package(OpenCV)` — it needs the SYSTEM OpenCV dev package
  (`libopencv-dev`, which ships `OpenCVConfig.cmake`). The Python
  `opencv-python-headless` wheel installed by `install_dpvslam.sh` does NOT
  provide the cmake config, so the wheel build dies with `CMake Error …
  Could not find a package configuration file provided by "OpenCV"` →
  `Failed building wheel for dpretrieval` (exit 1). **Fix: add
  `libopencv-dev` to the Dockerfile apt-get list.** Importantly, this is the
  LAST thing in the install: the expensive `dpvo` wheel (the nvcc sm_86
  CUDA-extension compile of DPVO + lietorch) BUILT GREEN this iter
  (~231 s, log lines 990-996) — that previously-unproven stage is now
  RETIRED. Only DPRetrieval + the probe gate remain unexercised; the next
  build should reach GREEN after the one-line apt fix. (Build-cache note:
  adding to the apt layer re-downloads torch + re-compiles dpvo, ~7-8 min,
  before reaching DPRetrieval again.)

- **Trap #8 (CONFIRMED — iter 10)**: `libopencv-dev` fixed Trap #7 (iter-8
  build log: `-- Found OpenCV: /usr (found version "4.5.4")`), but DPRetrieval's
  `CMakeLists.txt:6` does a SECOND `find_package(DBoW2 REQUIRED)` that also
  fails: `Could not find … DBoW2Config.cmake`. DPVO bundles DBoW2 as a
  **top-level git submodule** (`.gitmodules` path `DBoW2`, url
  `lahavlipson/DBoW2.git`); `git clone --recursive` fetches its SOURCE but
  nothing builds/installs it, so the cmake config DPRetrieval needs never
  exists. **Fix: build + `make install` the DBoW2 submodule in
  `install_dpvslam.sh` BETWEEN the DPVO wheel (step 7) and the DPRetrieval
  wheel (step 8):**
  ```bash
  cd "${DPVO_DIR}/DBoW2" && mkdir -p build && cd build
  cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)" && make install && ldconfig
  cd "${DPVO_DIR}"
  ```
  Verified upstream (read-only): the `lahavlipson/DBoW2` fork depends ONLY on
  OpenCV (already present — DLib is vendored in its `src/`, so NO new apt dep)
  and installs `DBoW2Config.cmake` to `/usr/local/lib/cmake/DBoW2/`, exactly
  where DPRetrieval's `find_package(DBoW2)` looks. The `probe_no_cuda_ipc.py`
  BUILD GATE has STILL never run — it is the last unexercised stage after
  DPRetrieval. (Build-cache: editing `install_dpvslam.sh` re-downloads torch +
  re-compiles dpvo, ~7-8 min, before reaching DBoW2 → DPRetrieval → probe.)

- **Trap #9 (CONFIRMED — iter 12)**: the upstream C++/CUDA build chain is now
  fully GREEN (`dpvo` AND `dpretrieval` both `Successfully built`, build_iter9.log
  L401/L461 — Traps #7+#8 retired). The build now fails ONLY at our own
  `probe_no_cuda_ipc.py` gate, and it is a **FALSE POSITIVE**: the REAL invariant
  PASSES (`cpu_fence_ok: true`, no missing fences — no live CUDA tensor crosses a
  process boundary), but the probe's secondary "no unaudited mp call site"
  tripwire over-collects 6 NON-RUNTIME files: (a) `build/lib.*/dpvo/{dpvo,stream}.py`
  (setuptools artifact COPIES of audited source), (b) `Pangolin/scripts/vcpkg/.../
  generatePortVersionsDb.py` (GUI/build tooling — DPViewer/Pangolin are never built
  or imported), (c) `evaluate_{euroc,icl_nuim,tum}.py` (sibling eval scripts for
  datasets we DON'T run — verified read-only at SHA 859bbbf to be structurally
  IDENTICAL to the audited `evaluate_kitti.py`: `Process(target=*_image_stream)`
  reader, `.cpu().numpy()` frames over a Queue, `.cuda()` only in the MAIN process
  after `queue.get()`). This is NOT the "STOP — do NOT fix" case (that requires
  `cpu_fence_ok: false`, a genuine shared-CUDA-tensor discovery). **Fix (1-file
  edit to `src/setup/probe_no_cuda_ipc.py`):** extend `iter_py_files` to also skip
  `build/` and `Pangolin/` (alongside the existing `pybind11/`, `DPViewer/`,
  `DPRetrieval/` skips), AND add the three sibling `evaluate_*.py` to the `AUDITED`
  allowlist with the verified CPU-Queue rationale — keeping the tripwire honest so a
  genuinely NEW mp call site in a runtime file still fails the build. Build-cache:
  the probe is a late COPY/RUN layer, so torch + dpvo + dpretrieval stay CACHED —
  the re-run reaches the probe in seconds (cheap, ~1 effective iter).

- **Trap #10 (CONFIRMED — iter 16)**: KITTI odometry sequences are a frame-RANGE
  SUBSET of their source raw drive, NOT the full drive. The Step-2 download ran,
  fetched the official poses+calib and the full raw `2011_10_03_drive_0027_sync.zip`
  (which is **18.35 GB**, not the ~4.7 GB the script comment guessed — the raw
  `_sync` zip is monolithic: 4 cameras + velodyne + oxts), and extracted **4544**
  color frames — but seq 00 GT has only **4541** poses, so the frame-count assert
  fired (`raw drive gave 4544 frames, expected 4541`). The official odometry→raw
  mapping (KITTI devkit `mapping/train_mapping.txt`) is a range, not the whole
  drive: **seq 00 = drive 0027 frames `000000..004540` (first 4541 of 4544); seq
  09 = drive 0033 frames `000000..001590` (first 1591)** — both start at frame 0.
  **Fix (1-file edit to `src/setup/download_kitti.py`):** add per-seq `start`/`end`
  to `SEQ_TO_RAW`, extract `sorted(frames)[start:end+1]`, and assert
  `len(all_frames) >= end+1` (raw drive must have AT LEAST the odometry count)
  instead of asserting full-drive equality. Disk note: the 18.35 GB peak blows
  `host_requirements.disk_gb: 12` transiently — acceptable here (435 GB free on D:,
  zip deleted post-extract → ~3 GB steady state), no smaller official source
  exists (odometry color zip = 65 GB), surface as an honest caveat. Cache note:
  the failure fires BEFORE the post-extract `unlink`, so the 18 GB zip stays in
  `runs/data/kitti/_cache/` — `_download` skips it on re-run; seq 00 re-extracts
  from cache, only seq 09's ~7 GB drive 0033 still downloads.

- **Trap #11 (CONFIRMED — iter 20; RETIRED — iter 22)**: the iter-22 run proved
  the `sys.path.insert(0, "/opt/DPVO")` fix works — `import dpvo` resolved the
  source tree, both sequences ran to completion (RUN_EXIT=0). Original diagnosis
  kept below for the record. — the Step-3 SLAM run dies at
  `from dpvo.dpvo import DPVO` → `dpvo/patchgraph.py:7 from .loop_closure.optim_utils
  import reduce_edges` → `ModuleNotFoundError: No module named 'dpvo.loop_closure'`.
  Root cause: DPVO's `dpvo/loop_closure/` dir has **no `__init__.py`** (only
  `loop_closure/retrieval/` has one), and `setup.py` uses `packages=find_packages()`,
  which stops descending at a dir lacking `__init__.py` — so the installed wheel
  omits BOTH `dpvo.loop_closure` and `dpvo.loop_closure.retrieval` (confirmed:
  `/usr/local/lib/python3.10/dist-packages/dpvo/loop_closure` is absent; the SOURCE
  tree `/opt/DPVO/dpvo/loop_closure/` HAS the files). Upstream never hits this: it
  runs `python evaluate_kitti.py` from the repo root, so `sys.path[0]=/opt/DPVO` and
  `import dpvo` resolves the SOURCE tree (Py3 namespace-package semantics paper over
  the missing init). Our wrapper runs `python src/run_dpvslam.py`, so
  `sys.path[0]=/workspace/src` → it imports the installed (loop_closure-less) wheel.
  **Fix (1-file edit to `src/run_dpvslam.py`, NO rebuild):** `sys.path.insert(0,
  "/opt/DPVO")` at module top so `import dpvo` resolves the source tree — reproduces
  upstream's run-from-repo-root model; the top-level CUDA exts (`cuda_ba`,
  `cuda_corr`, `lietorch_backends`) still resolve from site-packages. Fallback
  (costs a rebuild): add `dpvo/loop_closure/__init__.py` in `install_dpvslam.sh`
  before the DPVO `pip install`.

- **Finding #12 (CONFIRMED — iter 22; algorithmic, not a plumbing trap)**: with
  the full DPV-SLAM++ config (`LOOP_CLOSURE True` + `CLASSIC_LOOP_CLOSURE True`,
  `BACKEND_THRESH 32.0`, stride 2), **seq 00 fired 11 loop closures but seq 09
  fired ZERO** (`LC COUNT: 0`; start↔end 42.96 m apart). Both backends loaded
  correctly (ORBvoc.txt + LightGlue), poses are NaN-free, and wall-clock is far
  under ceiling (seq 00 309.6 s, seq 09 107.0 s) — so this is NOT an env failure.
  It is the genuine SLAM question the mission was built around: seq 09 is the
  canonical monocular loop-closure case, and at the default thresholds + stride 2
  the revisit was not detected. The **visible loop-closure hard-constraint (the
  layperson visual oracle) is therefore AT RISK** even though the numeric ATE
  oracle (primary metric) is independent and unmeasured. A follow-up mission
  should open here: try stride 1 (denser revisit sampling), a lower
  `BACKEND_THRESH`, or inspect whether seq 09's loop actually falls inside the
  trajectory the patch-graph retained. Do NOT treat seq-09 LC=0 as a bug to
  silently patch — measure ATE first; the loop may still close geometrically.

## Iter log (filled by mission executor)

(empty — mission is queued)

## Honest caveats to surface in postmortem

- Monocular only (no LiDAR, no IMU). Real autonomous-driving stacks fuse;
  M-007 is the SLAM-only baseline.
- KITTI is daytime, dry, well-lit. Adverse-condition generalisation (rain,
  night, low light) is the next-mission scope.
- DPV-SLAM++ is up-to-scale; we rely on the KITTI camera intrinsics to
  recover metric scale. Pure monocular SLAM without IMU has known drift in
  scale; reported alongside ATE.
