# Object Pose Estimation & Tracking — `streaming-3d-mot`

**Lead:** Dr. Hyunsu Kim (`hyunsu-kim`) — PhD KAIST 2020 (In So Kweon), postdoc TUM (Cremers), ex-Motional.
**Subagent:** `researcher-pose-hyunsu-kim`

> 🎯 **Path A in progress**: this pillar is being converted from simulated scaffold to **measured reproduction** on real nuScenes-mini. See [`MEASURED.md`](./MEASURED.md). The simulated runs below are kept for delta analysis.

## Mission

Streaming temporal 3D multi-object tracker (camera + LiDAR) that holds sub-5 cm position error through 4-second occlusions on nuScenes.

## Reading list

1. Xiang et al., **PoseCNN**, RSS 2018.
2. Yin et al., **CenterPoint**, CVPR 2021 — current MOT baseline.
3. Li et al., **BEVFormer**, ECCV 2022 — multi-view BEV features.
4. Weng et al., **AB3DMOT**, IROS 2020 — simple but strong baseline.
5. Wang et al., **StreamPETR**, ICCV 2023 — streaming temporal queries.

## Milestones

- **M1 (in progress)** Reproduce CenterPoint + AB3DMOT baseline on nuScenes-mini.
- **M2 (todo)** Integrate StreamPETR-style streaming queries.
- **M3 (todo)** Beat StreamPETR by ≥ 1.5 AMOTA on nuScenes val.

## Acceptance metrics

| Metric | Target |
| --- | --- |
| AMOTA (nuScenes val) | ≥ 0.78 |
| AMOTP (nuScenes val) | ≤ 0.50 |
| Occluded-track recall (4 s) | ≥ 0.70 |

## Visualization contract

Each run drops `runs/<run-id>.json`:

```json
{
  "runId": "...",
  "metrics": { "AMOTA": 0.74, "AMOTP": 0.55, "IDS": 312 },
  "bev": { "kind": "bev-tracks", "framesUrl": "/api/runs/<runId>/bev-frames.json" }
}
```

`bev-frames.json` is `[ { frameIdx, ego: {x,y,theta}, tracks: [{ id, cls, x, y, w, h, theta, conf }] } ]`.

The frontend renders an animated top-down canvas with persistent track-ID colors.
