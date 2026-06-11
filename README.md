# algorithm

Computer-vision research code — differentiable classical vision, visual
odometry / SLAM, image registration & super-resolution. Each piece is an
agent-authored experiment graded by an independent verifier on held-out data.

**Write-ups & results: https://www.whasuk.com**

## Layout

- `<pillar>/missions/<id>/` — per-mission sandbox: the code, tests, and the
  real measured runs.
- `<pillar>/shared/` — reusable per-pillar helpers (warp, pyramid, similarity, …).
- `_base/` — the standard torch + CUDA Docker base image.

Heavy datasets/weights are fetched on demand, not committed. The framework that
drives the agent is kept private.
