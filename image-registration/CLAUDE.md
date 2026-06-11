# `image-registration` pillar — operating manual

Read this BEFORE any mission-level CLAUDE.md. Mission rules can refine
these, but cannot relax them.

## What this pillar exists for

Differentiable image registration in PyTorch, oracled against SimpleITK,
in a clean greenfield (no legacy CV/AD stack baggage). The user is a
domain expert here, so they will sanity-check every step.

## Hard stack constraints

- **Language**: Python 3.11 only.
- **Numerical core**: PyTorch 2.4 (CPU build). `torch.autograd` MUST work
  end-to-end on every production code path. **No in-place ops that break
  autograd** (no `.add_()`, `.mul_()` on tensors that need grad).
- **Oracle**: SimpleITK 2.3.1. **Production code must NOT import
  SimpleITK** — it lives in `tests/eval_vs_simpleitk.py` only. Pretend
  SimpleITK doesn't exist when writing `src/`.
- **No NN training**. This is classical-IR-with-autograd-plumbing, not
  learned registration. No optimisers operating on neural network weights;
  the optimisation variables are registration parameters (affine 6-DoF,
  B-spline control grid).
- **No GPU assumptions**. Code must run correctly on CPU. GPU is a future
  optional, not a constraint today.
- **Determinism**: read `BLUEBERRY_SEED` env (default 42) and seed both
  `torch.manual_seed` and `numpy.random.seed` at the top of every entrypoint.

## Test oracle is law

The single source of truth for "did this mission succeed" is
`tests/eval_vs_simpleitk.py`. It compares our output against SimpleITK's
on the 5 standard fixtures. Pass criteria:

1. `max(our_rmse[fixture]) <= 1.1 * max(oracle_rmse[fixture]) + 1e-4` —
   our worst-case RMSE within 10% (multiplicative) + 1e-4 (additive) of
   SimpleITK's worst-case RMSE.
2. `differentiable_ok[fixture] == True` for ALL fixtures — every fixture's
   loss has finite `torch.autograd.grad` w.r.t. the registration params.

Either failure → mission `failed`. No exceptions, no "close enough".

## Mission-sandbox discipline (v3 greenfield rule)

You may **only edit** files under your mission's `sandbox_dir`
(`missions/M-NNN/`). The pillar root (this directory) is read-only from
inside a mission, with the exception of:

- Appending to `CHANGELOG.md` here ONLY if your discovery is pillar-wide
  (rare — most discoveries belong in your mission's own CHANGELOG).
- Adding to `shared/` once 2+ missions provably reuse the same helper
  (relaxed from 3+ during M-004 prep — see `shared/README.md`).

## Shared helpers (`shared/` directory)

The oracle prepends both `missions/<MISSION>/src/` AND `shared/` to
`sys.path` before importing your `register` module.  Priority:

```
1. missions/<MISSION>/src/   (your mission's code wins)
2. shared/                   (fallback — extracted M-002 stable helpers)
3. stdlib + site-packages
```

What you can `import` from `shared/` (no setup required):

- `from warp import affine_warp, bspline_warp, ALIGN_CORNERS`
- `from pyramid import gaussian_pyramid`
- `from regularizers import bending_energy, corner_anchor`
- `from similarity import ssd, ncc, ncc_cost`

If you need to tweak one — e.g., bspline_warp with a different padding
mode — write your own `src/warp.py`; the src path wins on import.

Full inventory: `algorithm/image-registration/shared/README.md`.

## Reference reading list (for brainstorm + mission planning)

- **Klein et al., "elastix: a toolbox for intensity-based medical image
  registration"**, TMI 2010 — §III is the canonical B-spline FFD reference.
- **Marquardt, "An algorithm for least-squares estimation of nonlinear
  parameters"**, JSIAM 1963 — LM, the optimiser of choice for affine.
- **Detlefsen, Freifeld, Hauberg, "Deep Diffeomorphic Transformer
  Networks"**, CVPR 2018 / MIDL 2020 derivatives — differentiable spatial
  transformer formalism.
- **Balakrishnan et al., "VoxelMorph"**, TMI 2019 — §III defines the
  differentiable spatial transformer the field standardised on.
- **Avants et al., "Symmetric diffeomorphic image registration with
  cross-correlation"**, MedIA 2008 — for context on the metric we ARE NOT
  optimising in M-002 (SSD only; CC/MI are future missions).

## Conventions

- `our_register(moving, fixed) -> (params, warped)` — every mission
  exposes this signature so the oracle script can call it uniformly.
- `params` is a dict-of-tensors. For affine: `{"matrix": (2,3)}` (homogeneous
  affine). For B-spline: `{"control_grid": (H_c, W_c, 2)}`.
- Image tensors are `(B=1, C=1, H, W)` PyTorch convention. Pixel intensity in
  `[0, 1]` float32. No `uint8` past the loader.

## What "looks right" to the user

The user is a domain expert. They will spot it if:
- You silently downsample
- You use a non-differentiable nearest-neighbour resample
- You declare success on a metric that isn't RMSE-in-fixed-frame
- You stop SSD at a local minimum that SimpleITK would have escaped

When unsure, **err on the side of telling the user in CHANGELOG** that
you noticed something weird, rather than burying it.

## Container & import gotchas (pinned — promoted from M-002, applies to every mission)

These are pillar-wide traps verified during M-002 iter 13~15.  Future
missions inherit them so you do not waste budget rediscovering them.

1. **`src/` MUST use absolute imports, never package-relative.**  The
   oracle imports the mission's `register` module via
   `sys.path.insert(0, src_dir); import_module("register")`, so every
   `src/` file is a **top-level module with no parent package**.
   `from .warp import ...` raises `ImportError: attempted relative
   import with no known parent package`.  Use `from warp import ...`,
   `from iclk import ...`, etc.

2. **`docker compose run` working_dir is `/workspace/algorithm/image-registration`**
   (fixed in compose after M-002).  Pillar-relative `tests/...` and
   `data/...` paths in the Makefile resolve correctly without a
   `-w` override.  If you ever need to run from repo root, override
   with `-w /workspace`.

3. **Run docker via PowerShell** (or `MSYS_NO_PATHCONV=1`): Git Bash
   mangles a `/workspace/...` CLI arg into
   `C:/Program Files/Git/workspace/...`.

4. **The Debian apt layer flakes** (`400 Bad Request`); a plain
   `docker compose build` retry fixes it.  No alternative mirror
   required.

5. **No double-backward through `F.grid_sample` on torch 2.4 CPU.**
   `aten::grid_sampler_2d_backward` has no derivative implemented, so
   any second-order autograd that differentiates *through* grid_sample
   raises `RuntimeError: derivative for aten::grid_sampler_2d_backward
   is not implemented`.  First-order `torch.autograd.grad` is fine;
   the trap is building a Hessian via `autograd.functional.hessian` or
   double-backward on a cost that contains grid_sample.  **For any
   implicit-diff / IFT solve**: assemble the fixed-point Hessian as a
   **Gauss-Newton `JᵀJ` from the solver's first-order steepest-descent
   images**, never via autograd double-backward.  This is what made
   `differentiable_ok=false` on all 5 fixtures at M-002 iter 15 even
   though the RMSE gate passed.

6. **Pooch is installed at runtime by `tests/generate_fixtures.py`** the
   first time `scipy.datasets.face()` is invoked (the `_face_256()` path).
   The install is silent + cached; falls back to band-limited noise if
   offline.  No action needed in mission code.
