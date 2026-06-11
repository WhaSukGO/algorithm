# Mission M-002 — operating manual

You (the executing agent) are working in a **greenfield sandbox** at
`algorithm/image-registration/missions/M-002/`. You may only modify files
under this directory.

You may **read** (not modify):
- `lab/missions/M-002.json` (this mission's spec)
- `algorithm/image-registration/CLAUDE.md` (pillar-level rules — inherits)
- `algorithm/image-registration/CHANGELOG.md`
- `algorithm/image-registration/tests/eval_vs_simpleitk.py` ONCE IT EXISTS (you may also CREATE/MODIFY this file — it sits at the pillar level by design because every mission's oracle script lives there)

You may **append** (not rewrite) to:
- `algorithm/image-registration/CHANGELOG.md` (only if discovery is pillar-wide; most discoveries belong in this mission's own CHANGELOG below)

## Goal recap (read every turn)

Match SimpleITK on 5 registration fixtures within RMSE 1e-4 (absolute) and
1.1× relative, fully differentiable end-to-end via `torch.autograd.grad`.

Oracle: `algorithm/image-registration/tests/eval_vs_simpleitk.py`
Pass: `max(our_rmse) ≤ 1.1 × max(oracle_rmse) + 1e-4` AND
`differentiable_ok == True` on all 5 fixtures.

## Stack (locked)

- Python 3.11, PyTorch 2.4 CPU
- SimpleITK 2.3.1 (**ORACLE ONLY** — never import in `src/`)
- pytest 8.3.3, matplotlib 3.9.2, numpy<2
- No NN training. No learned weights. No GPU assumptions.

## The approach (from brainstorm B-002.card-8)

**Inverse-Compositional Lucas-Kanade + 4-level Gaussian pyramid + mixed-precision LM + DEQ-style implicit differentiation.**

The full 11-step code plan lives in `lab/missions/M-002.json` under
`approach.code_plan`. Read it once at planning time. The plan is suggestive,
not prescriptive — if you discover a better ordering during execution, update
the mission spec's `code_plan` and explain why in this CHANGELOG.

## Key references

- Baker & Matthews, 'Lucas-Kanade 20 Years On', IJCV 2004, §3.2 — IC formulation
- Engel et al., 'DSO', TPAMI 2018, §4.2 — pyramid convergence radius
- Rueckert et al., 'FFD', TMI 1999, §III-C — B-spline bending energy
- Avants et al., 'NCC', MIA 2008, eq. 4 — differentiable similarity for MRI
- Bai et al., 'DEQ', NeurIPS 2019 — implicit-diff trick for the outer loop
- Higham, 'Accuracy and Stability', 2002 — Kahan summation

## Hard rules

1. **One transition per turn.** From the v3 state machine: `queued → planning → executing → measuring → evaluating → done | failed`. Pick exactly one transition per `mission.ps1` invocation; append exactly one `attempts[]` entry to the spec.

2. **Oracle is law.** If `python tests/eval_vs_simpleitk.py --strict --json` doesn't return a pass, the mission is not done. Do not move to `done` based on "looks right" or "passes my own tests."

3. **Greenfield discipline.** Never modify files outside `sandbox_dir` (except the oracle script at the pillar level + appending to CHANGELOGs). The validator and `MISSION_PROMPT.md` enforce this.

4. **Living memory.** Every turn, append one entry to `CHANGELOG.md` below. If you discover a new constraint worth pinning (gotcha, magic number, gauge fix), edit this `CLAUDE.md`.

## What "looks right" to the user

The user is a domain expert in image registration. They will spot it if:

- align_corners semantics are silently wrong (off-by-half-pixel)
- The bending-energy or anchor gauge is missing on FFD
- SSD is used on `brain_mri_real` where NCC is required
- Iteration is unrolled through autograd (memory blows up at 50+ iters)
- The float32 normal-equation solve causes condition-number drift near convergence
- The oracle script imports SimpleITK in a hot loop (slow) or doesn't use the same metric SimpleITK is configured for (unfair comparison)

When you suspect any of these, flag it in CHANGELOG.md — do not bury it.

## Standard signature

`our_register(moving, fixed, model: str = 'affine') -> (params, warped)`

`params` is a dict-of-tensors:
- `model='rigid'`: `{"rotation": (1,), "translation": (2,)}`
- `model='affine'`: `{"matrix": (2,3)}`
- `model='bspline'`: `{"control_grid": (H_c, W_c, 2)}`

Image tensors: `(1, 1, H, W)` float32 in `[0, 1]`. Never uint8 past the loader.

## Container & import gotchas (pinned — verified in the container, iter 13)

1. **`src/` MUST use absolute imports, never package-relative.** The oracle
   imports `register` via `sys.path.insert(0, src_dir); import_module("register")`,
   so it is a **top-level module with no parent package** — `from .warp import …`
   raises `ImportError: attempted relative import with no known parent package`.
   Use `from warp import …`, `from iclk import …`, etc. (Affected files were
   `register.py` and `iclk.py`.)
2. **`make data` / `make eval` paths are broken as written.** Compose pins
   `working_dir=/workspace` (repo root) but the Makefile uses pillar-relative
   `tests/…`. Run the **equivalent** command with
   `docker compose run --rm -w /workspace/algorithm/image-registration image-registration python tests/<script>.py …`.
   The Makefile/compose are outside the sandbox — do not try to edit them.
3. **Run docker via PowerShell** (or `MSYS_NO_PATHCONV=1`): Git Bash mangles a
   `/workspace/...` CLI arg into `C:/Program Files/Git/workspace/...`.
4. **The Debian apt layer flakes** (`400 Bad Request`); a plain `docker compose
   build` retry fixes it.
5. **No double-backward through `F.grid_sample` on torch 2.4 CPU** (verified in
   the container, iter 15). `aten::grid_sampler_2d_backward` has **no derivative
   implemented**, so any second-order autograd that differentiates *through*
   grid_sample raises `RuntimeError: derivative for aten::grid_sampler_2d_backward
   is not implemented`. First-order `torch.autograd.grad` is fine; the trap is
   building a Hessian via `autograd.functional.hessian` / double-backward on a
   cost that contains grid_sample. **Implication for the implicit-diff (Step 9)
   IFT solve:** assemble the fixed-point Hessian as a **Gauss-Newton `JᵀJ` from
   the solver's first-order steepest-descent images**, never via autograd
   double-backward. This is what made `differentiable_ok=false` on all 5 fixtures
   at iter 15 even though the RMSE gate passed.

## When you are stuck

If two consecutive turns measure the same RMSE within 1e-6, you are not
making progress; the state machine will fail the mission after three such
repeats (see SCHEMA.md). Better to honestly transition to `failed` with a
postmortem than to burn budget hill-climbing on noise.
