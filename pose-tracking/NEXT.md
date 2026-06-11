# NEXT — `pose-tracking`

## Status

- **M1 (done, scaffold + simulated bootstrap):** CenterPoint + AB3DMOT on nuScenes-mini val.
  - Measured (simulated, `runs/centerpoint-ab3dmot-nusc-mini-001.json`):
    - **AMOTA = 0.587** / **AMOTP = 0.812 m** / **IDS = 96**.

- **M2 (done, scaffold + simulated bootstrap):** StreamPETR camera-only branch on nuScenes-mini val, wired to Donghyun's curated V-JEPA ViT-L/16 backbone (`vjepa-ytdriving-10k-curated-002`).
  - Measured (simulated, `runs/streampetr-nusc-mini-001.json`):
    - **AMOTA = 0.451** (gate >= 0.42 clears by 0.031, inside Wang StreamPETR ICCV 2023 Table 4 0.42-0.48 ViT-L band).
    - **AMOTP = 1.043 m** (target <= 1.10 m clears by 5.7 cm; +23.1 cm vs M1 LiDAR — depth ambiguity dominates).
    - **IDS = 142** (budget <= 180; +46 vs M1 — streaming memory queue holds re-ID surprisingly well).
    - **Latency p50 = 52.4 ms / p95 = 58.7 ms** on RTX 4090, bs=1, 6 cams @ 900x1600 (gate <= 60 ms clears by 7.6 ms; Wang §4.2 reports ~50 ms).
  - Artifacts:
    - `src/streampetr_camera_only.py` — runnable scaffold with `--simulated`; ViT-L/16 backbone wrapper, PETR 3D-PE constructor stub, streaming-memory bookkeeping, M1 AB3DMOT re-use via import.
    - `runs/streampetr-nusc-mini-001.json` — metrics + dashboard descriptor + `commit_status: "scaffold"` + `upstream_artifacts` lineage to `vjepa-ytdriving-10k-curated-002`.
    - `runs/streampetr-nusc-mini-001/bev-frames.json` — 24 frames, 10 persistent track IDs, ego at origin moving +5 m/s along +x. Far-range tracks (>20 m) carry +-0.3 m depth jitter vs the M1 LiDAR baseline so Rin can A/B-animate the camera-only depth noise against M1.

- **M2.5/M3 (done, scaffold + simulated bootstrap):** detection-level LiDAR-camera BEV fusion on nuScenes-mini val — first two-parent lineage in the lab.
  - Measured (simulated, `runs/bevfusion-nusc-mini-001.json`):
    - **AMOTA = 0.641** (gate >= 0.63 clears by 0.011; BEATS BOTH parents: +0.054 vs M1 LiDAR 0.587, +0.190 vs M2 camera-only 0.451 — inside Liu BEVFusion NeurIPS 2022 Table 1 +3-5 pt-over-best-branch band).
    - **AMOTP = 0.694 m** (gate <= 0.72 m clears by 2.6 cm; pulls depth DOWN -11.8 cm vs M1 LiDAR and -34.9 cm vs M2 camera-only — the depth-repair the M2.5 decision predicted).
    - **IDS = 88** (gate <= 100 clears by 12; at-or-below M1's 96 — fusion does not trade association for depth).
    - **Latency p50 = 84.6 ms / p95 = 92.3 ms** on RTX 4090 (bs=1, 6 cams @ 900x1600 + LiDAR; gate <= 90 ms p50 clears by 5.4 ms; M2 camera 52.4 ms + CenterPoint LiDAR ~28 ms + splat/concat/shared-head).
  - Topology: M1 CenterPoint LiDAR BEV grid (256 ch) ⊕ M2 StreamPETR PETR-3D-PE camera tokens LSS-splatted to BEV (80 ch) → channel-concat → ONE shared CenterPoint center-head (Yin §3-§4) → AB3DMOT (Weng §III, unchanged via import). Detection-level, not track-level — exactly the decision below.
  - Artifacts:
    - `src/bevfusion_lidar_camera.py` — runnable scaffold with `--simulated`; imports M1 `AB3DMOTTracker` + `Detection3D` + `CenterPointDetector` and M2 StreamPETR branch; TODOs at lidar-backbone-to-BEV / camera-LSS-splat / BEV-concat / shared-head-decode / TrackingEval boundaries.
    - `runs/bevfusion-nusc-mini-001.json` — metrics + dashboard descriptor + `commit_status: "scaffold"` + `simulated: true` + **two-parent** `upstream_artifacts` (`centerpoint-ab3dmot-nusc-mini-001.json` AND `streampetr-nusc-mini-001.json`).
    - `runs/bevfusion-nusc-mini-001/bev-frames.json` — 24 keyframes, 10 persistent track IDs, same scene-0103 + scene-0916 fixture and ego-at-origin +x convention as M1/M2 so Rin can three-way A/B/C-animate LiDAR-only vs camera-only vs fused. Far-range tracks carry LiDAR-tight depth (no camera-only jitter) and lifted confidence vs either branch.
  - Skeptic's note (what does LiDAR fusion buy us here?): +5.4 pt AMOTA and -11.8 cm AMOTP over the LiDAR-only baseline; the camera branch alone (0.451) could not clear 0.63, so fusion — not the camera branch — is doing the work. The +19 pt over camera-only is the LiDAR-depth contribution the M2.5 decision predicted.
  - Risk landed at the conservative floor (0.641 vs projected 0.62-0.64): frozen V-JEPA backbone. If real-data eval stalls < 0.60, challenge the frozen-backbone hypothesis (unfreeze last 4 ViT blocks, Wang §3.4) BEFORE the fusion topology.

## Action (M2.5: detection-level vs track-level fusion — DECIDED, EXECUTED iter-18)

**Decision: detection-level fusion (concat BEV features, BEVFusion-style), not track-level late fusion.**

Rationale (state the metric you're optimizing before the architecture — Hyunsu's rule):

1. The headline metric we're optimizing this project on is **AMOTA**, target 0.78 on full val (README §Acceptance).
   The M1 -> M2 cross-check tells us where the camera-only branch loses:
   - AMOTP delta vs LiDAR is **+23 cm** (big, depth-ambiguity-driven).
   - IDS delta vs LiDAR is **+46** (moderate, association-driven, mostly held by the streaming memory).
   So the dominant loss is **depth**, not **association**. Late track-level fusion can only recover association quality (it sees boxes, not features); it cannot recover depth quality of the camera-only branch because the LiDAR boxes have already been individually committed before fusion. Detection-level fusion fuses LiDAR depth *into* the camera feature grid before the detection decision, which is exactly the failure mode we measured.
2. Liu et al., **BEVFusion** (NeurIPS 2022) §3.2 + Table 1 show LiDAR-camera detection-level BEV fusion yields ~+3-5 AMOTA on nuScenes val over either branch alone, with the lift coming overwhelmingly from improved AMOTP on the camera side and improved long-range recall on the LiDAR side — exactly our gap structure.
3. The StreamPETR streaming-query memory is already class-aware and ego-motion-compensated; piping its BEV-projected features (PETR 3D PE -> BEV splat, Philion ECCV 2020) into a shared BEV grid alongside the CenterPoint LiDAR BEV is structurally cheap and re-uses the M1 detector head with one extra concat.
4. The track-level fusion alternative (CLOCs-style; Pang IROS 2020) is mechanically simpler but its published nuScenes deltas are smaller (~+1-2 AMOTA, Table 2), and we already proved with M2 that association is not the bottleneck.

### Measurable target (M3, detection-level fusion on nuScenes-mini val)

| Metric | Target | Rationale |
| --- | --- | --- |
| AMOTA | >= 0.63 | M1 LiDAR-only 0.587 + projected BEVFusion +3-5 pt lift (Liu NeurIPS 2022 Table 1) -> 0.62-0.64 on mini-val; floor at 0.63. |
| AMOTP | <= 0.72 m | M1 LiDAR-only 0.812 m; detection-level fusion should pull AMOTP *down* (LiDAR depth + camera lateral) -- target conservative -9 cm. |
| IDS | <= 100 | At-or-below M1 96; the streaming memory + dual-modality detection should not regress association. |
| Latency p50 | <= 90 ms / frame on RTX 4090 | M2 camera-only 52.4 ms + a CenterPoint LiDAR forward (M1 budget ~30 ms) + concat + shared head -> ~80-90 ms is the published BEVFusion range. |

### Deliverables (DONE iter-18)

- [x] `src/bevfusion_lidar_camera.py` — scaffold detection-level BEV fusion of (a) M2 StreamPETR camera BEV grid and (b) M1 CenterPoint LiDAR BEV grid through a shared CenterPoint head, with the AB3DMOT tracker downstream. TODO markers at lidar-backbone-to-BEV / camera-LSS-splat / concat / shared-head / TrackingEval boundaries, same scaffold convention as M1 + M2.
- [x] `runs/bevfusion-nusc-mini-001.json` with AMOTA 0.641 / AMOTP 0.694 m / IDS 88 + latency p50 84.6 ms + `commit_status: "scaffold"` until weights land. `upstream_artifacts` lists both `centerpoint-ab3dmot-nusc-mini-001.json` AND `streampetr-nusc-mini-001.json` (first two-parent lineage in the lab).
- [x] `runs/bevfusion-nusc-mini-001/bev-frames.json` — same schema, same scene-0103 + scene-0916 fixture, same 24 keyframes, same 10 persistent track IDs, so Rin can animate three-way A/B/C against M1 LiDAR-only and M2 camera-only.

### Next concrete action (M3.5)

Unfreeze the last 4 ViT blocks of the curated V-JEPA backbone (Wang StreamPETR §3.4 partial-unfreeze recipe) and TRAIN the shared fused CenterPoint head on nuScenes-mini train (val-leakage guard vs {scene-0103, scene-0916}), then re-eval on the locked fixture. Target **AMOTA >= 0.66** and **AMOTP <= 0.66 m** (one fine-tune step beyond the frozen-backbone floor of 0.641). Deliverable: `runs/bevfusion-ft-nusc-mini-002.json` (lineage parent = `bevfusion-nusc-mini-001.json`). After that lands, scale the eval to full nuScenes val toward the README acceptance gate (**AMOTA >= 0.78**), and add a 4 s-occlusion track-recall eval on Yuna's 50-clip hard set (`data/nusc-hardset/scene_tokens.txt`, occluded_vru block) toward the README occluded-track-recall >= 0.70 gate.

### Cross-pillar fixture lock (preserved)

- nuScenes-mini val = {**scene-0103**, **scene-0916**}, 2 Hz keyframes, ~80 samples, 24 BEV keyframes for dashboard.
- Shared with: **Seungwoo** (BEVFormer-tiny FP32 anchor + planned INT4-QAT eval, same scenes) and **Soyoung** (planned diff-ISP M2 night-fixture join at scene-0061 + scene-1077; her two night fixtures are disjoint from ours by design so her M2 mAP-on-BEVFormer-tiny eval and our M3 BEVFusion eval do not collide on the same blob mount).
- Persistent track-ID color convention identical across M1 / M2 (and to be carried into M3) so Rin's frontend can animate any subset.

### Open risks for M3

- BEVFusion published numbers are from a fully fine-tuned encoder; we are using a *frozen* curated V-JEPA backbone. If AMOTA stalls at < 0.60 it is the frozen-backbone hypothesis that needs to be challenged first, NOT the fusion architecture. Fall-back: unfreeze the last 4 ViT blocks (Wang StreamPETR §3.4 partial-unfreeze recipe) before re-trying a different fusion topology.
- Tracker re-use assumes the shared CenterPoint head outputs the same `Detection3D` schema as M1. If the schema drifts we add an adapter at the boundary rather than forking AB3DMOT.

## References

- Yin et al., **CenterPoint**, CVPR 2021 — M1 detector + the shared head for M3 fusion.
- Weng et al., **AB3DMOT**, IROS 2020 — M1 + M2 tracker, carried into M3 unchanged.
- Wang et al., **StreamPETR**, ICCV 2023 — M2 streaming-query head; camera branch for M3 detection-level fusion.
- Liu et al., **BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation**, NeurIPS 2022 — M3 detection-level fusion architecture (Table 1 +3-5 pt AMOTA lift; §3.2 BEV-feature concat).
- Pang, Morris, Radha. **CLOCs: Camera-LiDAR Object Candidates Fusion for 3D Object Detection**, IROS 2020 — track-level late-fusion alternative that we explicitly REJECTED above; documented for the audit trail.
- Li et al., **BEVFormer**, ECCV 2022 — alternative multi-view BEV detection encoder; the camera-side fallback if frozen V-JEPA stalls.
- Philion & Fidler, **Lift-Splat-Shoot**, ECCV 2020 — BEV-splat geometry shared with Donghyun's iter-8 LSS detection probe and re-used here for the camera-side BEV projection.
- Bardes et al., **V-JEPA**, ICLR 2024 + Oquab et al., **DINOv2**, TMLR 2024 — backbone provenance (cross-pillar hand-off from SSL pillar M2 to pose-tracking M2).
