# Mission M-004 — operating manual

You are an **infra-audit-NOT** agent. You are building a real
multi-modal IR algorithm. M-002 (single-modality, SSD/NCC) is done;
this mission generalises to T1↔T2 where intensity correspondence is
broken and a new similarity metric is mandatory.

## Sandbox

You may **only modify** files under
`algorithm/image-registration/missions/M-004/`.

You may **read** anywhere — particularly:

- `lab/missions/M-004.json` (this spec)
- `lab/brainstorms/B-003.json` (your origin brainstorm — read once)
- `algorithm/image-registration/CLAUDE.md` (pillar rules — 6 container
  gotchas already pinned)
- `algorithm/image-registration/CHANGELOG.md` (pillar lab notes)
- `algorithm/image-registration/shared/` — **import these directly**:
  - `from warp import affine_warp, bspline_warp, ALIGN_CORNERS`
  - `from pyramid import gaussian_pyramid`
  - `from regularizers import bending_energy, corner_anchor`
  - `from similarity import ssd, ncc, ncc_cost`  (you'll ADD MIND in src/)
- `algorithm/image-registration/missions/M-002/src/*.py` — **reference
  only, do not import**. The shared/ helpers above were extracted from
  M-002 already; reading M-002's iclk.py / register.py / implicit_diff.py
  is a useful cribsheet for your own implementations of those modules.
- `algorithm/image-registration/tests/eval_vs_simpleitk.py` —
  pillar-level oracle (same write exception as M-002; you may extend
  the SITK metric switch but the file's CLI contract is fixed).

## Data layout & oracle wiring (PINNED iter 2 — do not relitigate)

- The pillar `Makefile` is **outside this sandbox and is NOT editable**
  (greenfield discipline; tests/ is the only pillar write-exception).
  `make eval`/`make eval-with-viz` invoke the oracle with `--data data/`.
- Therefore M-004 fixtures are written by
  `tests/generate_fixtures_t1t2.py --out data/` as:
  - index → `data/MANIFEST.json` (where `--data data/` finds it)
  - files → `data/m004/<fixture>/{t1.npy, t2.npy, meta.json}`
  - MANIFEST entry paths are relative to `data/` (e.g. `m004/f1/t1.npy`);
    keys are `fixed` (=t1.npy) and `moving` (=t2.npy) per oracle contract.
  This deviates from Step 0's literal `data/m004/MANIFEST.json` — resolved
  in favor of "oracle is law" (it reads `data/MANIFEST.json`).
- `make data` still runs the **M-002** generator — do NOT rely on it for
  M-004. At Step 9, generate via `docker compose run --rm image-registration
  python tests/generate_fixtures_t1t2.py --out data/`.
- The M-004 gate band is `--tolerance-abs 1e-3 --tolerance-rel 0.15`
  (goal.tolerance_band). `make eval`'s defaults are M-002's 1e-4 / 0.10, so
  at Step 9 pass the M-004 tolerances explicitly (invoke the oracle directly
  if the make target can't forward them).

## Goal recap (read every turn)

Match SITK MattesMutualInformation+BSpline within RMSE 1e-3 (absolute)
and 1.15× relative, fully differentiable end-to-end via
`torch.autograd.grad`, on 5 procedural T1↔T2 fixtures.

Oracle: `python algorithm/image-registration/tests/eval_vs_simpleitk.py --mission M-004 --data data/ --strict --json`

Pass: `max(our_rmse) ≤ 1.15 × max(oracle_rmse) + 1e-3`
  AND `differentiable_ok == True` on all 5 fixtures.

## Stack (locked)

- Python 3.11, PyTorch 2.4 CPU (per pillar CLAUDE.md)
- SimpleITK 2.3.1 (**ORACLE ONLY** — never import in `src/`)
- pytest 8.3.3, matplotlib 3.9.2, numpy<2
- **No NN training, no learned weights, no pretrained checkpoints**

## The approach (from B-003.card-8)

**MIND-SSC-12 (Heinrich 2013 symmetric 12-edge subset) + fused-separable-kernel + scale-aware ε + Kahan SSD, atop M-002's reused IC-LK + mixed-precision LM + DEQ implicit-diff.**

9-step code plan lives in `lab/missions/M-004.json` under
`approach.code_plan`. Read it once at planning time. Plan is
suggestive — if you discover a better ordering, update the spec's
code_plan and explain why in this CHANGELOG.

## Key references (B-003.card-8 anchors)

- Heinrich, 'MIND', MedIA 2012, §3.1 — base descriptor
- Heinrich, 'MIND-SSC', IEEE TMI 2013, Fig.2 — the 12-edge subset
- Baker & Matthews, 'Lucas-Kanade 20 Years On', IJCV 2004, §3 —
  IC-LK SD-image, extend to ∇MIND
- Higham, 'Accuracy and Stability', 2002 §4.3 — Kahan-equivalent
  float64 accumulation
- Mattes, 'PET-CT IR using MI', TMI 2003 — oracle metric
- Bai, Kolter, Koltun, 'DEQ', NeurIPS 2019 — implicit-diff outer-loop
- B-003 sibling cards 1-7 (read once for cross-pollination context)

## Hard rules

1. **One transition per turn** (v3 state machine).
2. **Oracle is law.** No moving to `done` based on "looks right" or
   "passes my own tests".
3. **Greenfield discipline** + pillar-write exception for `tests/`.
4. **Living memory.** Each turn, one entry in `CHANGELOG.md`. New
   gotcha → edit THIS file.

## Three CI-killer traps (you MUST verify, not assume)

These come from B-003.card-5 directly — if you don't verify each,
M-002's "iter 15 grid_sample double-backward" pattern repeats.

1. **`torch.exp(-D/V)` with V→0 produces inf → NaN gradient even with
   later clamping.** Clamp V BEFORE the div (`V = (V + eps).clamp(min=eps_floor)`),
   then divide. **gradcheck does NOT catch this** because it perturbs
   around non-flat points.

2. **Grouped conv for K=12 edges** needs weight shape `(12, 1, kH, kW)`
   with `groups=12` and input repeated to 12 channels. Off-by-one and
   you compute K identical SSDs.

3. **`align_corners=True` must match `shared/warp.py` exactly.** A
   0.5px coordinate offset between MIND compute and warp sample
   produces a constant ~0.3px RMSE bias that looks exactly like a
   regularizer-tuning problem for an entire day.

## FLOP-count != wall-time on CPU torch (pinned iter 6)

A perf target derived from *multiply count* does NOT translate to wall-time
on the CPU-only torch path. Verified Step 2: separable box patch-SSD cuts
k*k -> 2k mults (~2.5x FLOPs at k=5) but measured only ~1.17x median wall
speedup, because the box conv over a (B,12,H,W) stack is
memory-bandwidth / kernel-launch bound, and the separable path's two
full-tensor passes re-read+write the whole stack twice. The FLOP model only
pays off inside one fused C++/CUDA kernel — out of scope here.

Consequence for Steps 3/6 and any future fusion: state perf *guards* as
"not slower than the naive baseline" (regression guard), not as a FLOP-ratio
speedup target. Keep the real Step guarantee in the **correctness-equality**
tests (separable == unfused, gradcheck green), never in a timing assertion.
Re-tuning a timing assertion is allowed; relaxing a correctness equality is
not.

## DEQ + double-backward (M-002 carry-over)

`grid_sample` on torch 2.4 CPU has **no double-backward derivative**
implemented (pillar CLAUDE.md gotcha #5). Your implicit-diff Hessian
MUST be assembled as Gauss-Newton `JᵀJ` from the IC-LK SD-images,
NEVER via autograd double-backward. This is the exact lesson M-002
iter 15 learned the hard way.

## Standard signature

`our_register(moving, fixed, model: str = 'affine',
              similarity: str = 'mind_ssc') -> (params, warped)`

- `model` ∈ {'rigid', 'affine', 'bspline'} (rigid optional)
- `similarity` ∈ {'mind_ssc', 'ssd', 'ncc'} — default mind_ssc for M-004
- params is dict-of-tensors (shared/warp.py convention)
- Image tensors `(1, 1, H, W)` float32 [0, 1]; both T1 and T2 in [0, 1]

## MIND-SSC viz contract (Step 7)

When `--save-images <DIR>` is passed, emit per-fixture:

- `<DIR>/<fixture>/mind_fixed.png` — 2×3 grid of the 6 dominant SSC
  channels of MIND(I_fixed), each tile grayscale, normalized
  per-tile to [0,1].
- `<DIR>/<fixture>/mind_moving.png` — same for MIND(I_moving)
- `<DIR>/<fixture>/mind_our_warped.png` — MIND(warp(I_moving, φ_ours))
- `<DIR>/<fixture>/mind_oracle_warped.png` — MIND(warp(I_moving, φ_sitk))

Frontend `RegistrationBeforeAfter` already scaffolded for these paths
(commit 3c1b27e). Don't shadow the API allowed-files list — emit
those exact 4 names.

## What "looks right" to the user

The user is a domain expert; they will spot it if:

- MIND-SSC variance ε is global instead of per-level scale-aware
- gradcheck at float64 was skipped
- Inner loop unrolls autograd (memory blows up)
- A patch SSD silently computes identical results across the K=12
  edges (grouped-conv off-by-one)
- Oracle is run with wrong Mattes hyperparameters (bins, sampling%)

Flag in CHANGELOG; never bury.

## Oracle determinism caveat (PINNED iter 16 — carry into honest_caveats)

The iter-15 `SetMetricSamplingPercentage(0.20, seed=SITK_SAMPLING_SEED)`
pins *which* voxels SITK Mattes-MI samples, but does **not** pin the
**thread count**. SITK evaluates the metric multi-threaded and the float
reduction order across threads is not fixed, so `oracle_rmse` jitters
run-to-run (~3.8% observed at iter 16: `oracle_rmse_max` 0.4358 → 0.4526).
**Our side is fully deterministic** (`our_rmse_max` byte-identical). The
**pass verdict is robust** — `our_rmse_max ≈ 0.250` clears the threshold
(~0.50–0.52) by ~2× under any plausible oracle jitter — so this does not
threaten pass/fail, but it IS a real v3-C limitation that MUST appear in
`result.honest_caveats`. Full byte-determinism fix (for a future mission):
add `sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)` to the oracle
and re-measure.

## When you are stuck

Same fail-fast rule as M-002: two consecutive turns with same RMSE
within 1e-6 → no progress signal → transition to `failed` with
postmortem after the third such repeat. Honest failure > burning the
remaining budget on noise.
