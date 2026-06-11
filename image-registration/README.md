# `image-registration` — v3 pillar

> Greenfield pillar for differentiable image registration missions. Built
> from scratch under v3 (Anthropic 4-lesson) constraints. No legacy
> mmdet3d / nuScenes baggage.

## What lives here

- **`Dockerfile`** — pytorch 2.4 + SimpleITK 2.3.1 + matplotlib + pytest.
  CPU-only by default (registration on 256² images doesn't need GPU);
  GPU passthrough is optional via `docker-compose.gpu.yml`.
- **`Makefile`** — wrapper around `docker compose run`. Targets:
  `build / shell / smoke / data / test / eval / viz / clean`.
- **`CLAUDE.md`** — pillar-level operating manual. Every mission inherits
  the constraints declared here.
- **`CHANGELOG.md`** — pillar-level lab notes (append-only).
- **`data/`** — 5 standard registration fixtures (translate, rotate,
  affine, b-spline, brain MRI).
- **`tests/eval_vs_simpleitk.py`** — oracle verification script. **The
  authoritative pass/fail check** for any mission under this pillar.
- **`shared/`** — extracted helpers, only populated once 3+ missions need
  the same code. Starts empty.
- **`missions/M-NNN/`** — per-mission greenfield sandboxes. Each one starts
  empty (`src/ tests/ runs/` + the two memory files) and the mission's
  agent builds it out.

## Why a new pillar

v2's `pose-tracking` pillar carried mmdet3d + nuScenes + CenterPoint —
brownfield. M-001 fought that brownfield, failed, and gave us the lesson
that greenfield is where framework-style autonomous loops actually work
(Huntley: *"no way in heck would I use the framework in an existing code base"*).

This pillar is the cleanest possible test of the v3 design: a domain the
human user is genuinely an expert in (image registration + simplex), a
deterministic reference oracle (SimpleITK), small fixtures (CPU-tractable),
and zero pre-existing code for the agent to drag forward.

## First mission

`M-002`: differentiable affine + B-spline registration in PyTorch matching
SimpleITK within RMSE 1e-4 on 5 standard fixtures, with end-to-end
`torch.autograd.grad` working on every fixture. See `lab/missions/M-002.json`
and `missions/M-002/CLAUDE.md` once promoted.
