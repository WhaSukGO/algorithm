"""AB3DMOT-style tracking on top of CenterPoint detections.

Reads detections.pkl, runs per-class Hungarian assignment over center-distance
gated cost, with a constant-velocity Kalman state per track.  Emits:
    - tracks.json       (nuScenes TrackingEval format)
    - bev-frames.json   (BlueBerry BEV viewer format; see frontend/components/BevTracksViewer.tsx)

Tracker hyperparameters mirror the simulated scaffold (see
src/baseline_centerpoint_ab3dmot.py) so the only delta vs the simulated run
attributes to real detections.

Run inside container:
    python algorithm/pose-tracking/src/measured/run_tracking.py \
        --detections runs/MEASURED-001/detections.pkl \
        --tracks-out runs/MEASURED-001/tracks.json \
        --bev-out    runs/MEASURED-001/bev-frames.json
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    from filterpy.kalman import (
        KalmanFilter,
        MerweScaledSigmaPoints,
        UnscentedKalmanFilter,
    )
    from scipy.optimize import linear_sum_assignment
except ImportError as exc:  # pragma: no cover
    print(f"[run_tracking] missing runtime deps: {exc}", file=sys.stderr)
    # --selftest exercises only the pure-Python geometry helpers
    # (cost_3d_giou and friends), which need neither numpy nor filterpy/scipy.
    if not any(flag in sys.argv for flag in ("--help", "-h", "--selftest")):
        sys.exit(127)


# Per-class center-distance gate (meters).  AB3DMOT defaults; works fine for AMOTA.
GATE_M = {
    "car": 2.0, "truck": 2.5, "bus": 2.5, "trailer": 2.5,
    "construction_vehicle": 2.5,
    "pedestrian": 1.0, "motorcycle": 1.5, "bicycle": 1.5,
    "traffic_cone": 1.0, "barrier": 1.5,
}
# nuScenes TrackingEval only scores the 7 movable classes
# (nuscenes.eval.tracking.constants.TRACKING_NAMES).  Static classes
# (barrier, traffic_cone) and the rare construction_vehicle are detected
# by CenterPoint but excluded from tracking eval.  Track them internally
# for the BEV viewer, but drop when writing tracks.json.
TRACKING_NAMES = {"bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck"}
MIN_HITS = 3
MAX_AGE = 2

# Per-class track-lifecycle hyperparameters (Step 5): (min_hits, max_age, score_thr).
#   min_hits  — consecutive associations before a track is emitted (confirmation).
#   max_age   — misses tolerated before a track is deleted.
#   score_thr — detection confidence pre-filter applied before association.
# Small fast agents (bicycle/motorcycle) keep max_age=3 so a short, easily-
# occluded track survives the gaps it routinely hits at intersections.  Step 6b
# (MEASURED-002 regression fix): the original score_thr=0.05 + min_hits=1 floor
# flooded the tracker with weak two-wheeler detections (bicycle/motorcycle
# AMOTA=0.000, FP=3506/2569, FAF=4328/3172), dragging overall AMOTA to 0.376 —
# below the 0.471 baseline.  Raised their score_thr 0.05→0.15 (match car/truck)
# to pre-filter weak detections before they seed tracks, and min_hits 1→2 to
# require a second confirming hit.  Step 6c (MEASURED-002 re-measure: AMOTA rose
# to 0.4228 but RECALL collapsed to 0.4992 vs baseline 0.668): the hard
# score_thr=0.15 floor on the healthy/high-GT classes deleted low-confidence TPs
# BEFORE the tracker, truncating the confidence-driven AMOTA recall sweep at
# ~0.50 — exactly the high-recall region where the baseline earned its 0.471.
# So drop the hard floor on car/truck/bus/trailer/pedestrian (score_thr→0.0; let
# detection confidence drive the recall sweep as in the baseline) and relax the
# two-wheelers 0.15→0.10 (keep min_hits=2/max_age=3 to hold the FP flood down via
# track lifecycle, not a confidence floor).  Falls back to DEFAULT_HYPER for any
# class not listed (e.g. the BEV-only static classes).
CLASS_HYPER = {
    "bicycle": (2, 3, 0.10), "motorcycle": (2, 3, 0.10),
    "pedestrian": (3, 2, 0.0),
    "car": (3, 2, 0.0), "truck": (3, 2, 0.0),
    "bus": (3, 2, 0.0), "trailer": (3, 2, 0.0),
}
DEFAULT_HYPER = (MIN_HITS, MAX_AGE, 0.0)

# Velocity-residual covariance (m²/s²) for the Mahalanobis term (Step 2).
# Diagonal & isotropic by default; tunable per the sweep in Step 7.  Units are
# (m/s)², matching CenterPoint's vx,vy velocity head and the CTRV state's v.
VEL_COV = [[1.0, 0.0], [0.0, 1.0]]

# Per-class association cost weights (w_giou, w_vel) for the Step 3 blend
# w_giou*0.5*(1-giou) + w_vel*(1-exp(-d²/2)).  Weights sum to 1 so the blended
# cost stays in [0, 1) and the 1e6 distance-gate sentinel remains separable.
# Large rigid vehicles favour shape overlap (GIoU); small fast agents
# (bicycle/motorcycle) lean on the velocity residual since their boxes are tiny
# and GIoU is noisy.  Tunable in the Step 7 sweep.  Default (0.5, 0.5).
CLASS_WEIGHTS = {
    "car": (0.4, 0.6), "truck": (0.4, 0.6), "bus": (0.4, 0.6),
    "pedestrian": (0.6, 0.4),
    "bicycle": (0.7, 0.3), "motorcycle": (0.7, 0.3),
}

# ──────────────────────────────────────────────────────────────────────────
# CTRV motion model (Step 4).
#
# Replaces the 4-state constant-velocity KalmanFilter with a 5-state
# Constant-Turn-Rate-and-Velocity model driven by an Unscented Kalman Filter:
#   state z = [x, y, theta, v, omega]   (position, heading, speed, yaw-rate)
#   meas  = [x, y, theta]               (CenterPoint gives oriented boxes)
# CTRV captures turning agents (the ω term) that the CV model smears, which is
# where AB3DMOT loses ID continuity on bicycles/motorcycles at intersections.
#
# USE_CTRV is a fallback flag: set False to revert to the original CV filter
# (e.g. if the UKF proves unstable on mini).  Every state read goes through the
# Track.pos()/velocity()/heading() accessors so the rest of the pipeline is
# agnostic to which model is active.
USE_CTRV = True
DT = 0.5  # nuScenes keyframe interval (s); CTRV transition step.


def _norm_angle(a: float) -> float:
    """Wrap an angle to (-π, π]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ctrv_fx(state, dt):
    """CTRV state transition.  state = [x, y, theta, v, omega].

    Uses the closed-form turning solution; falls back to the straight-line
    (ω→0) limit when |omega| is tiny to avoid the 1/omega singularity.
    """
    x, y, theta, v, omega = state
    if abs(omega) < 1e-6:
        x_n = x + v * math.cos(theta) * dt
        y_n = y + v * math.sin(theta) * dt
        theta_n = theta + omega * dt
    else:
        theta_n = theta + omega * dt
        x_n = x + (v / omega) * (math.sin(theta_n) - math.sin(theta))
        y_n = y + (v / omega) * (math.cos(theta) - math.cos(theta_n))
    return np.array([x_n, y_n, _norm_angle(theta_n), v, omega])


def _ctrv_hx(state):
    """Measurement function: observe [x, y, theta] from the CTRV state."""
    return np.array([state[0], state[1], state[2]])


def _angle_residual(a, b):
    """Element-wise residual a-b with the heading component (index 2) wrapped."""
    r = np.subtract(a, b)
    r[2] = _norm_angle(r[2])
    return r


def _angle_mean(dim: int):
    """Build a sigma-point mean fn that averages the heading dim circularly."""
    def mean(sigmas, Wm):
        out = np.zeros(dim)
        sum_sin = sum_cos = 0.0
        for i in range(len(sigmas)):
            out += Wm[i] * sigmas[i]
            sum_sin += Wm[i] * math.sin(sigmas[i][2])
            sum_cos += Wm[i] * math.cos(sigmas[i][2])
        out[2] = math.atan2(sum_sin, sum_cos)
        return out
    return mean


def _make_ctrv_ukf(det: dict) -> "UnscentedKalmanFilter":
    """Construct a CTRV UKF seeded from a detection's pose + velocity."""
    # alpha controls the sigma-point spread: λ+n = alpha²·(n+kappa).  Two prior
    # values failed: alpha=1e-3 gave λ+n≈5e-6 (spread √≈0.0022), too tight, and
    # alpha=0.3 gave λ+n=0.45 (spread fine) BUT a large NEGATIVE central weight
    # W_c[0]=λ/(λ+n)+(1−α²+β)=−4.55/0.45+2.91≈−7.2, which — combined with the
    # custom atan2 angle-mean — reconstructed P with eigenvalues ≪−1e-6 that the
    # jitter could not repair.  alpha=1.0 → λ=0, λ+n=5 (spread √5≈2.24) and
    # W_c[0]=0/5+(1−1+2)=+2.0 (POSITIVE central weight) removes the dominant
    # source of indefiniteness.  (Step 5c fix.)
    points = MerweScaledSigmaPoints(n=5, alpha=1.0, beta=2.0, kappa=0.0)
    ukf = UnscentedKalmanFilter(
        dim_x=5, dim_z=3, dt=DT, fx=_ctrv_fx, hx=_ctrv_hx, points=points,
        x_mean_fn=_angle_mean(5), z_mean_fn=_angle_mean(3),
        residual_x=_angle_residual, residual_z=_angle_residual,
    )
    theta = det["theta"]
    # Signed speed along heading from CenterPoint's (vx, vy) velocity head.
    v0 = det.get("vx", 0.0) * math.cos(theta) + det.get("vy", 0.0) * math.sin(theta)
    ukf.x = np.array([det["x"], det["y"], theta, v0, 0.0])
    ukf.P = np.diag([10.0, 10.0, 1.0, 10.0, 1.0])
    ukf.R = np.diag([1.0, 1.0, 0.5])          # [x, y, theta] meas noise
    ukf.Q = np.diag([0.01, 0.01, 0.01, 0.1, 0.1])  # let v, omega adapt
    return ukf


# ──────────────────────────────────────────────────────────────────────────
# 3D generalized-IoU cost (Step 1).
#
# Operates on oriented BEV boxes (x, y, l, w, theta) extruded in z by (z, h).
# BEV intersection is computed exactly via Sutherland–Hodgman clipping of one
# rotated rectangle by the other (both convex), multiplied by the 1-D z-overlap
# to get the 3-D intersection volume.  The GIoU penalty uses the axis-aligned
# enclosing box (standard rotated-GIoU approximation), so the returned value is
# in [-1, 1].  The additive cost contribution used by step_per_class (Step 3)
# is 0.5 * (1 - giou) ∈ [0, 1].
#
# Self-contained (math only) — deliberately avoids a shapely dependency so the
# container image is unchanged and no human dependency-approval gate is needed.
# ──────────────────────────────────────────────────────────────────────────
def _bev_corners(box: dict) -> list[tuple[float, float]]:
    """Four BEV corners of an oriented box, in order around the rectangle.

    l is the extent along the heading (theta), w the perpendicular extent.
    """
    cx, cy = box["x"], box["y"]
    dx, dy = box["l"] / 2.0, box["w"] / 2.0
    c, s = math.cos(box["theta"]), math.sin(box["theta"])
    local = ((dx, dy), (dx, -dy), (-dx, -dy), (-dx, dy))
    return [(cx + lx * c - ly * s, cy + lx * s + ly * c) for lx, ly in local]


def _signed_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def _poly_area(poly: list[tuple[float, float]]) -> float:
    return abs(_signed_area(poly))


def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the polygon wound counter-clockwise (positive signed area)."""
    return poly if _signed_area(poly) >= 0.0 else poly[::-1]


def _clip_polygon(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Sutherland–Hodgman clip of `subject` by convex CCW polygon `clip`."""
    def inside(p, a, b):  # left of directed edge a→b (CCW ⇒ interior)
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0

    def intersect(p1, p2, a, b):
        x1, y1 = p1; x2, y2 = p2; x3, y3 = a; x4, y4 = b
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-12:
            return p2
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    output = subject
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp, output = output, []
        if not inp:
            break
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            cur_in, prev_in = inside(cur, a, b), inside(prev, a, b)
            if cur_in:
                if not prev_in:
                    output.append(intersect(prev, cur, a, b))
                output.append(cur)
            elif prev_in:
                output.append(intersect(prev, cur, a, b))
    return output


def cost_3d_giou(box_a: dict, box_b: dict) -> float:
    """Generalized 3D IoU of two oriented boxes; returns giou ∈ [-1, 1].

    Each box is a dict with keys x, y, z, l, w, h, theta.  Cost contribution
    (Step 3) is 0.5 * (1 - giou).
    """
    ca = _ensure_ccw(_bev_corners(box_a))
    cb = _ensure_ccw(_bev_corners(box_b))
    area_a, area_b = _poly_area(ca), _poly_area(cb)

    bev_inter = _poly_area(_clip_polygon(ca, cb))

    za0, za1 = box_a["z"] - box_a["h"] / 2.0, box_a["z"] + box_a["h"] / 2.0
    zb0, zb1 = box_b["z"] - box_b["h"] / 2.0, box_b["z"] + box_b["h"] / 2.0
    z_inter = max(0.0, min(za1, zb1) - max(za0, zb0))

    inter_vol = bev_inter * z_inter
    vol_a, vol_b = area_a * box_a["h"], area_b * box_b["h"]
    union = vol_a + vol_b - inter_vol
    if union <= 0.0:
        return 0.0
    iou = inter_vol / union

    xs = [p[0] for p in ca] + [p[0] for p in cb]
    ys = [p[1] for p in ca] + [p[1] for p in cb]
    bev_enc = (max(xs) - min(xs)) * (max(ys) - min(ys))
    z_enc = max(za1, zb1) - min(za0, zb0)
    enc_vol = bev_enc * z_enc
    if enc_vol <= 0.0:
        return iou
    return iou - (enc_vol - union) / enc_vol


# ──────────────────────────────────────────────────────────────────────────
# Velocity-aware Mahalanobis cost (Step 2).
#
# CenterPoint emits a per-detection velocity (vx, vy).  A track carries a
# predicted velocity from its motion model (CV now; CTRV after Step 4).  The
# residual r = [det.vx - track_vx, det.vy - track_vy] is scored by the squared
# Mahalanobis distance d² = rᵀ Σ⁻¹ r under the velocity covariance Σ (VEL_COV),
# then squashed to a bounded cost 1 - exp(-d²/2) ∈ [0, 1) so it adds cleanly to
# the GIoU term in step_per_class (Step 3).
# ──────────────────────────────────────────────────────────────────────────
def _track_pred_velocity(track: "Track") -> tuple[float, float]:
    """Predicted (vx, vy) of a track, agnostic to CV vs CTRV state layout.

    Delegates to Track.velocity(), which decodes either the CV state
    [x, y, vx, vy] (2-D column vector) or the CTRV state [x, y, theta, v, omega]
    (1-D UKF vector → vx = v·cosθ, vy = v·sinθ).
    """
    return track.velocity()


def cost_mahalanobis_velocity(det: dict, track: "Track", cov=None) -> float:
    """Velocity-residual Mahalanobis cost in [0, 1) (Step 2).

    cov defaults to the module constant VEL_COV (diag(1, 1) m²/s²).
    """
    if cov is None:
        cov = VEL_COV
    tvx, tvy = _track_pred_velocity(track)
    r = np.array([det.get("vx", 0.0) - tvx, det.get("vy", 0.0) - tvy], dtype=float)
    cov_inv = np.linalg.inv(np.asarray(cov, dtype=float))
    d2 = float(r @ cov_inv @ r)
    return 1.0 - math.exp(-d2 / 2.0)


def _selftest() -> int:
    """Sanity checks for cost_3d_giou: identical→1, disjoint→<0 (Step 1)."""
    base = {"x": 0.0, "y": 0.0, "z": 0.0, "l": 4.0, "w": 2.0, "h": 1.5, "theta": 0.0}

    g_same = cost_3d_giou(base, base)
    assert abs(g_same - 1.0) < 1e-6, f"identical boxes giou={g_same} != 1"

    far = dict(base, x=100.0, y=100.0)
    g_far = cost_3d_giou(base, far)
    assert g_far < 0.0, f"disjoint boxes giou={g_far} not < 0"

    # Half-length shift along heading → partial overlap, well inside [-1, 1].
    part = dict(base, x=2.0)
    g_part = cost_3d_giou(base, part)
    assert -1.0 <= g_part <= 1.0, f"partial giou={g_part} out of range"
    assert g_far < g_part < g_same, "ordering disjoint < partial < identical violated"

    # Rotated 90° but co-centred → real overlap, giou should be positive.
    rot = dict(base, theta=math.pi / 2.0)
    g_rot = cost_3d_giou(base, rot)
    assert g_rot > 0.0, f"co-centred rotated giou={g_rot} not > 0"

    print(
        f"[selftest] OK  identical={g_same:.4f}  disjoint={g_far:.4f}  "
        f"partial={g_part:.4f}  rotated90={g_rot:.4f}"
    )
    return 0


class Track:
    _next_id = 1

    def __init__(self, det: dict):
        self.id = Track._next_id
        Track._next_id += 1
        self.cls = det["cls"]
        if USE_CTRV:
            # CTRV state [x, y, theta, v, omega] via UKF; theta is filtered.
            self.kf = _make_ctrv_ukf(det)
            self._regularize_P()  # PD-project the seed P (Step 5c fix)
        else:
            # CV state [x, y, vx, vy]; z/dims/theta carried separately (const).
            self.kf = KalmanFilter(dim_x=4, dim_z=2)
            self.kf.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
            self.kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
            self.kf.P *= 10.0
            self.kf.R *= 1.0
            self.kf.Q *= 0.01
            self.kf.x[:2, 0] = [det["x"], det["y"]]
            self.kf.x[2:, 0] = [det.get("vx", 0.0), det.get("vy", 0.0)]
        self.z = det["z"]; self.w = det["w"]; self.l = det["l"]; self.h = det["h"]
        # self.theta is the last-measured heading; for CTRV the filtered heading
        # lives in the state and is preferred via heading() — this stays as the
        # CV-path value and a fallback.
        self.theta = det["theta"]; self.conf = det["conf"]
        self.hits = 1
        self.misses = 0
        self.age = 1

    # ── State accessors: hide the CV vs CTRV layout from the rest of the code ──
    def pos(self) -> tuple[float, float]:
        x = self.kf.x
        if USE_CTRV:
            return float(x[0]), float(x[1])
        return float(x[0, 0]), float(x[1, 0])

    def velocity(self) -> tuple[float, float]:
        x = self.kf.x
        if USE_CTRV:  # CTRV: vx = v·cosθ, vy = v·sinθ
            theta, v = float(x[2]), float(x[3])
            return v * math.cos(theta), v * math.sin(theta)
        return float(x[2, 0]), float(x[3, 0])  # CV: [x, y, vx, vy]

    def heading(self) -> float:
        if USE_CTRV:
            return _norm_angle(float(self.kf.x[2]))
        return self.theta

    def _regularize_P(self) -> None:
        """Project the UKF covariance onto the PD cone so the next
        sigma_points() Cholesky cannot fail (Step 5c fix).  The atan2 circular
        angle-mean can reconstruct P with genuinely negative eigenvalues; a
        tiny +εI jitter (the Step 5b approach) is insufficient when those
        eigenvalues are ≪ −1e-6.  Symmetrize, eigen-decompose, floor every
        eigenvalue at 1e-3, and rebuild — guaranteeing min-eigenvalue ≥ 1e-3
        regardless of UKF round-off."""
        P = (self.kf.P + self.kf.P.T) / 2.0
        w, V = np.linalg.eigh(P)
        w = np.maximum(w, 1e-3)
        self.kf.P = (V * w) @ V.T

    def predict(self) -> None:
        self.kf.predict()
        if USE_CTRV:
            self._regularize_P()
        self.age += 1

    def update(self, det: dict) -> None:
        if USE_CTRV:
            self.kf.update(np.array([det["x"], det["y"], det["theta"]]))
            self._regularize_P()
        else:
            self.kf.update(np.array([[det["x"]], [det["y"]]]))
        # Update non-tracked fields with current measurement.
        self.z = det["z"]; self.w = det["w"]; self.l = det["l"]; self.h = det["h"]
        self.theta = det["theta"]; self.conf = det["conf"]
        self.hits += 1
        self.misses = 0

    def to_dict(self) -> dict:
        x, y = self.pos()
        vx, vy = self.velocity()
        return {
            "id": self.id, "cls": self.cls,
            "x": x, "y": y, "z": self.z,
            "w": self.w, "l": self.l, "h": self.h,
            "theta": self.heading(),
            "vx": vx, "vy": vy,
            "conf": self.conf,
        }


def step_per_class(
    detections: list[dict], tracks: list[Track], gate: float, cls: str,
) -> list[Track]:
    """One frame of tracking for ONE class.

    Association cost is the class-conditioned blend (Step 3)
        w_giou * 0.5*(1-giou)  +  w_vel * (1-exp(-d²/2))
    over pairs that pass the cheap center-distance pre-gate; far pairs keep the
    1e6 sentinel so the Hungarian solver never matches them.
    """
    w_giou, w_vel = CLASS_WEIGHTS.get(cls, (0.5, 0.5))
    max_age = CLASS_HYPER.get(cls, DEFAULT_HYPER)[1]
    for t in tracks:
        t.predict()

    if detections and tracks:
        cost = np.zeros((len(tracks), len(detections)))
        for i, t in enumerate(tracks):
            tx, ty = t.pos()
            t_box = {
                "x": tx, "y": ty, "z": t.z,
                "l": t.l, "w": t.w, "h": t.h, "theta": t.heading(),
            }
            for j, d in enumerate(detections):
                dist = ((tx - d["x"]) ** 2 + (ty - d["y"]) ** 2) ** 0.5
                if dist > gate:  # cheap pre-gate: skip the GIoU/Mahalanobis work
                    cost[i, j] = 1e6
                    continue
                c_giou = 0.5 * (1.0 - cost_3d_giou(t_box, d))
                c_vel = cost_mahalanobis_velocity(d, t)
                cost[i, j] = w_giou * c_giou + w_vel * c_vel
        ri, ci = linear_sum_assignment(cost)
        matched_dets = set()
        matched_tracks = set()
        for r, c in zip(ri, ci):
            if cost[r, c] < 1e6:
                tracks[r].update(detections[c])
                matched_dets.add(c)
                matched_tracks.add(r)
        # Unmatched tracks age; unmatched detections become new tracks.
        for i, t in enumerate(tracks):
            if i not in matched_tracks:
                t.misses += 1
        for j, d in enumerate(detections):
            if j not in matched_dets:
                tracks.append(Track(d))
    else:
        for t in tracks:
            t.misses += 1
        for d in detections:
            tracks.append(Track(d))

    return [t for t in tracks if t.misses <= max_age]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AB3DMOT over CenterPoint detections.")
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--tracks-out", type=Path, required=True)
    p.add_argument("--bev-out", type=Path, required=True)
    args = p.parse_args(argv)

    with args.detections.open("rb") as f:
        per_sample = pickle.load(f)
        # new schema:
        #   { sample_token: {"detections": [...], "ego_translation": [3],
        #                    "ego_rotation": [4 quat w,x,y,z]} }
        # All detection coords are in GLOBAL frame.

    sample_tokens = list(per_sample.keys())  # insertion order = scene order
    per_class_tracks: dict[str, list[Track]] = defaultdict(list)

    # nuScenes TrackingEval format.
    eval_results: dict[str, list[dict]] = {}
    # BlueBerry BEV viewer format (ego-centric for visualization).
    bev_frames: list[dict] = []

    import numpy as np
    from pyquaternion import Quaternion

    for frame_idx, token in enumerate(sample_tokens):
        entry = per_sample[token]
        dets = entry["detections"]
        ego_t = np.array(entry["ego_translation"])
        ego_q = Quaternion(entry["ego_rotation"])  # global rotation of ego
        # Inverse ego rotation: takes a global-frame vector and yields ego-frame.
        ego_q_inv = ego_q.inverse
        R_global_ego = ego_q.rotation_matrix
        R_ego_global = ego_q_inv.rotation_matrix
        ego_yaw_global = ego_q.yaw_pitch_roll[0]

        eval_results[token] = []
        bev_tracks = []

        per_class_dets: dict[str, list[dict]] = defaultdict(list)
        for d in dets:
            per_class_dets[d["cls"]].append(d)

        for cls, cls_dets in per_class_dets.items():
            gate = GATE_M.get(cls, 2.0)
            min_hits, _max_age, score_thr = CLASS_HYPER.get(cls, DEFAULT_HYPER)
            # Per-class confidence pre-filter (Step 5): drop low-score detections
            # before association so they never seed or sustain a track.
            cls_dets = [d for d in cls_dets if d["conf"] >= score_thr]
            per_class_tracks[cls] = step_per_class(cls_dets, per_class_tracks[cls], gate, cls)
            for t in per_class_tracks[cls]:
                if t.hits < min_hits:
                    continue
                td = t.to_dict()  # GLOBAL frame
                # ── nuScenes TrackingEval payload: keep GLOBAL frame ──
                if cls in TRACKING_NAMES:
                    eval_results[token].append({
                        "sample_token": token,
                        "translation": [td["x"], td["y"], td["z"]],
                        "size": [td["w"], td["l"], td["h"]],
                        "rotation": _yaw_to_quat(td["theta"]),
                        "velocity": [td["vx"], td["vy"]],
                        "tracking_id": str(td["id"]),
                        "tracking_name": cls,
                        "tracking_score": td["conf"],
                    })
                # ── BEV viewer payload: transform back to EGO frame for display ──
                center_ego = R_ego_global @ (np.array([td["x"], td["y"], td["z"]]) - ego_t)
                theta_ego = td["theta"] - ego_yaw_global
                bev_tracks.append({
                    "id": td["id"], "cls": cls,
                    "x": float(center_ego[0]), "y": float(center_ego[1]),
                    "w": td["w"], "h": td["l"],
                    "theta": float(theta_ego),
                    "conf": td["conf"],
                })

        bev_frames.append({
            "frameIdx": frame_idx,
            "ego": {"x": 0.0, "y": 0.0, "theta": 0.0},  # tracks already in ego frame above
            "tracks": bev_tracks,
        })

    args.tracks_out.parent.mkdir(parents=True, exist_ok=True)
    with args.tracks_out.open("w") as f:
        json.dump({"results": eval_results, "meta": {
            "use_camera": False, "use_lidar": True, "use_radar": False,
            "use_map": False, "use_external": False,
        }}, f)
    with args.bev_out.open("w") as f:
        json.dump(bev_frames, f)
    print(f"[done] tracks={args.tracks_out}  bev_frames={args.bev_out}")
    return 0


def _yaw_to_quat(yaw: float) -> list[float]:
    """Rotation about Z only — nuScenes tracking format wants [w, x, y, z]."""
    import math
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    raise SystemExit(main())
