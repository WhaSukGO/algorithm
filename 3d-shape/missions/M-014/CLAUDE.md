# Mission M-014 — operating manual (PILOT: differentiable TTO beats a frozen depth SOTA on its OOD weakness)

Greenfield sandbox: `algorithm/3d-shape/missions/M-014/`. Edit only here (+ spec,
CHANGELOG, append-only findings ledger on terminal).

## What this mission is — the lab's NEW direction (BET-3)

After BET-1 died (M-013: diff-IRLS loses to MAGSAC++ at *inference accuracy* — the
wrong axis), the pivot: **differentiability as the LEVER, not the metric.** A
non-learnable method (MAGSAC++) cannot adapt per-scene; a differentiable one can.

So: take a **FROZEN** monocular-depth foundation model (Depth-Anything-v2 or
similar). It has a *documented* weakness — **out-of-domain scale + spatially-varying
affine distortion**. Add a **lightweight differentiable test-time optimization (TTO)**
that adapts only a small subspace (low-rank decoder params / a thin affine field),
per-image, using sparse-depth or geometric self-consistency — and **beat the frozen
model's own raw output** on an OOD depth benchmark.

- **Strong baseline = the SOTA frozen model itself** (NOT a weak baseline). Beating
  it is meaningful — and it has a KNOWN exploitable weakness, so winning is plausible.
- **Differentiability is the lever**: TTO is gradient-based; the frozen model can't
  self-adapt. This is where differentiability genuinely wins.
- This is a **PILOT** — ONE frozen model, ONE OOD benchmark slice. Prove the signal
  before scaling.

## Hypothesis (Organ ②)
> A lightweight differentiable TTO (adapt a low-rank decoder subspace, frozen
> backbone) recovers a meaningful fraction of Depth-Anything-v2's OOD error:
> AbsRel reduction ≥ +0.01 vs the frozen raw output, using sparse-depth / geometric
> self-consistency, NO backbone retraining. Falsified if reduction ≤ 0.

## Hard constraints (gate the oracle)
1. **Frozen backbone weights UNCHANGED** — only the thin TTO/adapter params move
   (verify: backbone state_dict sha256 identical before/after). Else it's not "TTO
   on a frozen model" — it's fine-tuning (a different, bigger claim).
2. Apples-to-apples: baseline (frozen raw output) and ours (frozen + TTO) use the
   SAME model, SAME input image, SAME eval protocol/crop.
3. Oracle DETERMINISTIC and EXITS 0 on any clean run; AbsRel/δ1 carried in JSON,
   never the exit code (M-012 gotcha [[gotcha_oracle_exit_mirrors_target]]).

## Reuse (Organ ③ — builds_on A-001)
A-001 = the lab's implicit-diff / fixed-point optimization engine. The TTO inner
loop is differentiable optimization on a fixed point — A-001's machinery may
transfer (or plain SGD on the adapter may suffice; try the simple thing first).

## Data / compute
Frozen Depth-Anything-v2 weights + ONE OOD benchmark (e.g. NYUv2 / KITTI / DDAD
held-out domain). Fetch turn-free (`tools/fetch_verified.py`, `blocked`). Tiny-first
(~10 images) before the full slice. blueberry-base:latest, **single-process GPU**
(frozen inference + a small optimizer — no multiprocess, no CUDA-IPC risk; safe on
this host unlike M-006). Env is invisible baseline.

## v3.3 flow
queued→planning→executing→measuring→verifying (independent evaluator re-runs the
oracle, park turn-free if long)→evaluating→done. Emit a finding; postmortem notes
BET-3 update; Director runs `/agenda fold M-014`.

## Pilot guardrail
If the OOD weakness is already mostly closed by the frozen model (AbsRel reduction
~0 on tiny), that is a FAST falsification — record it honestly and stop; do NOT
chase the target by un-freezing the backbone or per-benchmark tuning (that voids
the claim).
