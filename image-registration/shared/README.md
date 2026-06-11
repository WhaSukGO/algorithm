# `algorithm/image-registration/shared/`

Stable, mission-independent helpers for image-registration missions.
Extracted from M-002 after the v3-design "3+ missions trigger extraction"
heuristic was relaxed in favor of director-anticipated reuse for M-004.

## Import contract

The pillar oracle (`tests/eval_vs_simpleitk.py`) prepends both
`missions/<MISSION>/src/` AND `shared/` to `sys.path` before importing the
mission's `register` module.  Path priority is:

```
1. missions/<MISSION>/src/   (mission's own code wins)
2. shared/                   (fallback)
3. stdlib + site-packages
```

So a mission can:
- import `from warp import affine_warp` → uses `shared/warp.py` (default)
- shadow it by writing its own `src/warp.py` (mission-specific tweak)

This mirrors how `PYTHONPATH` overrides work in production systems.

## What lives here (Mission B output, extracted 2026-05-29)

| Module | Lines | Purpose |
|---|---|---|
| `warp.py` | ~200 | `affine_warp(img, matrix)` + `bspline_warp(img, control_grid)` via `F.grid_sample(mode='bilinear', padding_mode='border', align_corners=True)`. Backward (sampling-map) semantics so IC-LK hot loop needs no matrix inverse. |
| `pyramid.py` | ~110 | `gaussian_pyramid(img, levels=4, sigma=1.0)` — separable 1D conv, finest-first list, anti-alias-then-decimate, decimation phase 0 to keep (0,0) sample fixed under align_corners=True. |
| `regularizers.py` | ~170 | `bending_energy(control_grid)` closed-form quadratic (Rueckert 1999 §III-C) + `corner_anchor()` gauge fix. λ_bend ≈ 1e-2 default. |
| `similarity.py` | ~125 | `ssd(a, b)` Kahan-style float64 reduction + `ncc(a, b)` signed global Pearson + `ncc_cost(a, b) = 1 - ncc` (lower-is-better adaptor). All autograd-safe, gradcheck-verified. |

## What's NOT here (and why)

| M-002 module | Reason kept in M-002 src/ |
|---|---|
| `iclk.py` | Uses SSD-shaped residual internally; M-004 may swap for MIND-residual.  Move to shared/ only after a 2nd consumer also uses SSD-LM unchanged. |
| `implicit_diff.py` | Gauss-Newton Hessian is solver-specific; could share but cost is low to copy.  Move after M-004 confirms the GN-Hessian pattern is stable. |
| `register.py` | Mission entrypoint — by definition mission-specific. |

## Adding to shared/

Heuristic going forward:
- 2 stable consumers (now: M-002 + M-004 via this extraction) is enough.
- Module must have **clean external API** (no mission-private state).
- Module must have **gradcheck-style tests** somewhere in the lab.
- Bump pillar `CHANGELOG.md` when adding.
