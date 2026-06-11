# M-014 CHANGELOG

Append one entry per turn (v3-B). Format:
```
## YYYY-MM-DD HH:MM — iter N: <from> → <to>
- <one-sentence summary>
- <file/artifact touched>
- <observation worth carrying forward>
```

---

## 2026-06-01 — iter 0: scaffolded (queued)
- PILOT for BET-3 (the lab's new direction after BET-1 died): does a lightweight
  DIFFERENTIABLE test-time optimization beat a FROZEN depth SOTA (Depth-Anything-v2)
  on its documented OOD scale/affine weakness? Win axis = per-scene adaptation
  (where differentiability is the lever), NOT static inference accuracy (where
  classical wins). serves_bet=BET-3, builds_on=[A-001], cold_start.
- Files: lab/missions/M-014.json, this sandbox's CLAUDE.md.
- Carry forward: backbone MUST stay frozen (sha256 check); oracle exits 0 on clean
  run; tiny-first; if OOD weakness already closed -> FAST honest falsification, no
  backbone un-freezing.

## 2026-06-01 13:09 — iter 1: queued → planning
- Elaborated the 10-step plan: single-process GPU preflight (fail-fast), frozen
  Depth-Anything-v2 SMALL w/ sha256 lock, OOD slice = NYUv2-test or KITTI-Eigen
  sparse-GT (final pick at Step-3 executing turn, tiny --limit 10 first, turn-free
  fetch), STRONG baseline = frozen raw, the science = per-image diff TTO of a thin
  affine/scale field (+optional low-rank decoder), Adam first / A-001 only if needed.
- File: lab/missions/M-014.json (approach.code_plan_elaboration added; status=planning).
- Carry forward: THE leakage trap — adaptation supervision (sparse pts / self-consistency)
  MUST be DISJOINT from eval pixels, or the AbsRel reduction is fake. Oracle must
  enforce + report the split. Next turn = Step 1 preflight (planning → executing).

## 2026-06-01 — iter 2: planning → executing
- Step 1 (preflight) scaffold authored: Dockerfile (pure blueberry-base — DA-v2
  install deferred to Step 2), docker-compose.yml (service `3d-shape`,
  SINGLE-process GPU, runtime-only GPU reservation, NO ipc:host — unlike M-006),
  src/setup/preflight.py (4 probes: torch import, CUDA visible, finite seeded CUDA
  matmul, single-process assertion; exits non-zero on any fail for fail-fast).
- Files: Dockerfile, docker-compose.yml, src/setup/preflight.py (3 files, ≤3 v3-D).
- Carry forward: coding only this turn (no Docker per planning→executing). Next
  executing turn RUNS the preflight (`docker compose run --rm 3d-shape python
  src/setup/preflight.py`); a non-zero exit ⇒ fail-fast to `failed` (preflight-failed),
  never enter the science loop on a host-incompat. Base image must exist first
  (`docker build -t blueberry-base:latest algorithm/_base` if missing).

## 2026-06-01 22:45 — iter 3: executing → executing
- RAN code_plan Step 1 preflight via `docker compose run --rm 3d-shape python
  src/setup/preflight.py` (launched OS-detached per [[gotcha_docker_detached_launch]]
  to dodge the sandboxed-Bash SIGKILL). Exit 0, all 4 probes green: torch 2.3.1 /
  CUDA 12.1, NVIDIA GeForce RTX 3080 Laptop GPU (compute_capability 8.6), finite
  seeded CUDA matmul, single-process. Host is compatible — NO preflight-failed route.
- Files/artifacts: runs/preflight.out (JSON probe report), runs/preflight.err;
  side-effect: image blueberry-m014-depth:latest built from the pure-base Dockerfile.
- Carry forward: host confirmed good — next executing turn starts code_plan Step 2
  (frozen Depth-Anything-v2 SMALL/vits load + backbone state_dict sha256 lock). The
  Dockerfile install block (pinned DA-v2 clone + small deps) lands THEN, not now.
  The .err pull-access-denied warning is benign (compose tried a registry pull
  before building locally) — not an error.

## 2026-06-01 23:00 — iter 4: executing → executing
- AUTHORED code_plan Step 2 (frozen model), coding only (no Docker this turn,
  per executing→executing): the FROZEN Depth-Anything-v2 loader + the backbone
  sha256 "frozen lock". Chose HuggingFace `transformers` (AutoModelForDepthEstimation,
  Small/vits) over a source clone — the TTO is a thin affine+scale field on the
  OUTPUT, so decoder internals aren't needed and the M-006/M-007 clone+CUDA-ext
  surface is avoided. load_frozen_depth_anything() eval()s + requires_grad_(False)
  every param; backbone_fingerprint() is an order-independent sha256 over the full
  state_dict (key|dtype|shape|bytes) — the value hard_constraint #1 checks identical
  before/after TTO. __main__ smoke asserts n_trainable_params==0 and that a forward
  doesn't move the fingerprint (non-zero exit on violation).
- Files (3, ≤3 v3-D): src/setup/install_depth_anything.sh (pinned transformers
  4.44.2 / huggingface_hub 0.24.6 / safetensors 0.4.4 — sits on torch 2.3.1 +
  numpy<2 ABI; NO weights baked in), Dockerfile (added the COPY+RUN install block),
  src/model/load_depth_anything.py (loader + fingerprint + predict_depth + smoke).
- Carry forward: next executing turn is the RUN — `docker compose build 3d-shape`
  (transformers layer) then `docker compose run --rm 3d-shape python
  src/model/load_depth_anything.py --json` (OS-detached per [[gotcha_docker_detached_launch]]).
  First load pulls the ~100 MB Small checkpoint into the HF cache (runtime, not
  build — env-is-baseline). Record the printed backbone_sha256 as the lock; assert
  n_trainable_params==0. Then Step 3 = the OOD slice fetch (turn-free pending_job).
