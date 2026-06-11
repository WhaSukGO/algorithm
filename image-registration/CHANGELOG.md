# `image-registration` pillar — changelog

Append-only. Each entry is one calendar-day-or-mission. Newest at top.

Cross-link to mission CHANGELOGs (`missions/M-NNN/CHANGELOG.md`) for
mission-internal detail. This file is for findings that affect *future*
missions in this pillar.

---

## 2026-05-29 — director added `--save-images` to oracle (Mission B side-work, concurrent with M-002 iter 7)

`tests/eval_vs_simpleitk.py` got a new `--save-images DIR` flag.  When
set, each fixture writes `DIR/<fixture>/{moving,fixed,our_warped,oracle_warped}.png`
as 8-bit grayscale PNGs (requires Pillow — already in the pillar
Dockerfile).  Behavior is strictly additive: every existing
invocation (including `make eval`) is unaffected.

**For M-002's Step 11 agent**: invoke the oracle as

```
python tests/eval_vs_simpleitk.py \
  --mission M-002 --data data/ --strict --json \
  --save-images missions/M-002/runs/MEASURED-001 \
  > missions/M-002/runs/MEASURED-001.json
```

The PNGs land at the exact path the frontend `RegistrationBeforeAfter`
component reads from (via `/api/artifact-image/...`), so the
`/measurements/MEASURED-001` page renders the moving / ours warped /
oracle warped / fixed quadruple per fixture without any extra wiring.
Without this flag the viz still works -- it just shows metrics only.

A failed PNG write is logged to stderr but does NOT fail the eval (the
JSON gate is still law).

## 2026-05-29 — director pre-built pillar test rig (Mission B side-work, concurrent with M-002 iter 1)

While M-002's the research loop was in `planning` (iter 1), the director wrote
the two pillar-level test-rig files the agent's elaborated `code_plan`
identified as Step 0 and Step 10:

- `tests/generate_fixtures.py` — deterministic generator for the 5 standard
  fixtures (`synth_translate`, `synth_rotate15`, `synth_affine`,
  `bspline_random_2d`, `brain_mri_real`). Self-contained (no external data
  downloads); `brain_mri_real` is procedurally generated to mimic MRI
  characteristics (T1-like contrast + multiplicative bias field) — flagged
  in `data/<fixture>/meta.json`. Seeded from `BLUEBERRY_SEED` (default 42).
  Run: `make data` or `python tests/generate_fixtures.py --out data/`.
- `tests/eval_vs_simpleitk.py` — oracle comparison. Loads `MANIFEST.json`,
  imports `our_register` from
  `missions/<MISSION>/src/register.py`, runs both sides, compares image-RMSE
  in [0, 1] space (oracle's spacing/origin set to (1, 0) so SITK matches
  pixel space — no physical-vs-normalized coord ambiguity). Reports
  `differentiable_ok` per fixture via `torch.autograd.grad`. Gracefully
  handles missing `register.py` by reporting `implementation_missing` and
  exiting 2 (vs 1 for "exists but failed gate").

**Why pre-built**: L1 (test oracle obsession) is structurally stronger if
the test exists *before* the implementation. The agent writes code to
satisfy a fixed oracle rather than co-evolving both — eliminates the
"agent grades its own homework" risk.

**Carry-forward for M-002 agent**:
- Step 0 is DONE. Don't regenerate fixtures.
- Step 10 is DONE for the oracle harness itself; agent only needs to
  implement `src/register.py` with the contracted signature
  `our_register(moving, fixed, model='affine'|'bspline') -> (params, warped)`.
- Returned `params` tensors MUST have `requires_grad=True` (the oracle's
  differentiability gate fails silently otherwise — reports
  `no_params_with_requires_grad`).
- Image RMSE is computed in float64 internally to avoid float32
  accumulation noise dominating the 1e-4 budget. Our impl is free to
  stay in float32 for the warp.
- SITK uses `LBFGSB` for B-spline, `RegularStepGradientDescent` for
  rigid/affine, multi-resolution shrink `[4, 2, 1]` with smoothing
  `[2.0, 1.0, 0.0]`. If you want a fairer head-to-head, mirror the
  shrink/smoothing schedule in your pyramid.

## 2026-05-29 — pillar scaffolded (v3 Phase 1.5)

Pillar created from scratch under the v3 ruleset:

- `Dockerfile` — python:3.11-slim + CPU torch 2.4 + SimpleITK 2.3.1 +
  matplotlib + pytest + pillow + scipy. CPU-only by design (256² images,
  no need to fight with CUDA on Windows).
- `docker-compose.yml` — single service, repo bind-mounted at
  `/workspace`, `BLUEBERRY_SEED=42` baked in.
- `Makefile` — `build / rebuild / shell / smoke / data / eval / clean`.
- `CLAUDE.md` — pillar-level hard constraints (Python 3.11, torch 2.4
  CPU, SimpleITK confined to `tests/`, no NN training, no GPU
  assumptions, deterministic seeding).
- `data/`, `tests/`, `missions/`, `shared/` — empty placeholders; first
  mission populates them.

No code yet. Mission M-002 (after brainstorm B-002) will be the first
mission to populate `missions/M-002/` and contribute its
oracle-comparison script to `tests/eval_vs_simpleitk.py`.

**Carry-forward to next mission**: SimpleITK 2.3.1 + numpy<2 is the
known-good combo. SimpleITK 2.4 drops Python 3.8 but is otherwise
compatible — bumping later is safe.
