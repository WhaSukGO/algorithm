# Mission M-005 — operating manual

You are doing a **data-swap validation** of M-002/M-004's IR
algorithm against REAL paired T1↔T1 longitudinal data.  No synthetic
warp this time — the alignment problem comes entirely from real
session-to-session head pose + minor scan-day intensity variance on
the same subject (sub-001 of OpenNeuro ds007328, 3 sessions 6/25/31
days apart).

This is the SIMPLEST mission yet — mono-modal, single subject, real
data but small motion.  Budget 12 iter reflects that: most code is
reused from `shared/` and M-002.

## Sandbox

You may **only modify** files under
`algorithm/image-registration/missions/M-005/`.

You may **read** anywhere:

- `lab/missions/M-005.json` (this spec)
- `algorithm/image-registration/CLAUDE.md` (pillar rules — 6 container
  gotchas already pinned, esp. #3 align_corners + #5 grid_sample
  double-backward)
- `algorithm/image-registration/shared/` — **import these directly**:
  - `from warp import affine_warp, bspline_warp, ALIGN_CORNERS`
  - `from pyramid import gaussian_pyramid`
  - `from regularizers import bending_energy, corner_anchor`
  - `from similarity import ssd, ncc, ncc_cost`
- `algorithm/image-registration/missions/M-002/src/*.py` and
  `algorithm/image-registration/missions/M-004/src/*.py` —
  **reference only, do NOT import**.  M-002's iclk.py and
  implicit_diff.py are the closest cribsheet for your own modules.
- `algorithm/image-registration/tests/eval_vs_simpleitk.py` — pillar
  oracle.  Should work with `--data data/m005/` reading
  `data/m005/MANIFEST.json`.  If it doesn't, that's a one-line fix at
  the pillar level (same write exception M-002 / M-004 used).

## Goal recap (read every turn)

Match SITK `MeanSquares` + BSplineTransform within RMSE 1e-3
(absolute) and 1.15× relative, fully differentiable end-to-end via
`torch.autograd.grad`, on **3 real longitudinal T1↔T1 pairs**.

Oracle: `python algorithm/image-registration/tests/eval_vs_simpleitk.py --mission M-005 --data data/m005/ --strict --json --tolerance-abs 1e-3 --tolerance-rel 0.15`

Pass: `max(our_rmse) ≤ 1.15 × max(oracle_rmse) + 1e-3`
  AND `differentiable_ok == True` on all 3 fixtures.

## Data (already generated)

3 fixture pairs at `data/m005/`:

- `f1_nov06_to_dec01` — sub-001, ses Nov 6 → Dec 1 (25 days)
- `f2_dec01_to_dec07` — sub-001, ses Dec 1 → Dec 7 (6 days)
- `f3_nov06_to_dec07` — sub-001, ses Nov 6 → Dec 7 (31 days)

Each fixture: `fixed.npy` (target T1 slice) + `moving.npy` (source T1
slice) + `meta.json` (`model="bspline"`, `sitk_metric="mean_squares"`).
Both are 256×256 float32 [0, 1].  Middle axial slice extracted from
the 2mm-isotropic T1w NIfTI (defaced) by
`tests/generate_fixtures_longitudinal.py`.

## Stack (locked)

- Python 3.11, PyTorch 2.4 CPU
- SimpleITK 2.3.1 (**ORACLE ONLY** — never import in `src/`)
- pytest 8.3.3, numpy<2
- **No NN training, no learned weights, no pretrained checkpoints**

## The approach (Director, no brainstorm — algorithm settled)

**M-004 stack stripped to mono-modal SSD** (since T1↔T1 intensity
correspondence holds for same subject + same scanner).  Reuse
`shared/{warp, pyramid, regularizers, similarity.ssd}`; write thin
`src/{register, iclk, implicit_diff}.py` ports of M-002's pattern.

If SSD fails on any fixture (intensity drift between sessions larger
than expected), promote to NCC.  MIND-SSC is overkill here — defer to
M-006+ if NCC is also insufficient.

## Hard rules (carry-over from pillar)

1. **One transition per turn** (v3 state machine).
2. **Oracle is law.** No moving to `done` based on "looks right".
3. **Greenfield discipline** + pillar-write exception for `tests/`.
4. **Living memory.** One CHANGELOG entry per turn. New gotcha → edit
   THIS file.

## Pillar gotchas (already pinned, verify don't reinvent)

From `algorithm/image-registration/CLAUDE.md`:

1. `src/` uses absolute imports (no `from .x import y`)
2. compose `working_dir=/workspace/algorithm/image-registration` (no -w needed)
3. Run docker via PowerShell (or `MSYS_NO_PATHCONV=1`)
4. apt mirror flakes — retry
5. **No double-backward through `F.grid_sample`** — GN-Hessian only
6. pooch auto-installed by fixture gen (not relevant for M-005)

## Standard signature

`our_register(moving, fixed, model: str = 'bspline',
              similarity: str = 'ssd') -> (params, warped)`

- `model` default `'bspline'` for longitudinal (small non-rigid head pose)
- `similarity` default `'ssd'` (mono-modal); `'ncc'` fallback
- params is dict-of-tensors (`{"control_grid": (H_c, W_c, 2)}` for bspline)
- Image tensors `(1, 1, H, W)` float32 [0, 1]

## When you are stuck

Same fail-fast as M-002/M-004: two consecutive turns same RMSE within
1e-6 → transition to `failed` with postmortem after the third repeat.
Honest failure > burning budget on noise.

## What "done" looks like (after Step 6 measure)

- `runs/MEASURED-001.json` exists (Shape B wrapped)
- `make eval`-equivalent passes the gate
- CHANGELOG final entry
- Postmortem in `lab/missions/M-005-postmortem.md` mirrored from
  sandbox if anything non-trivial happened
