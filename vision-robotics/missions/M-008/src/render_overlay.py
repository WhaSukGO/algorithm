#!/usr/bin/env python3
"""M-008 visual oracle — render M-007's DPV-SLAM++ KITTI trajectories on aerial imagery.

Companion to ``eval_kitti.py`` (the numeric oracle).  Per the pillar rule
"numeric oracle and visual oracle read the SAME trajectory file", this script
loads the identical TUM estimates + KITTI GT poses, applies the SAME Sim3
alignment (``align(correct_scale=True)``) so the monocular estimate lands in the
GT metric frame, georeferences both into lat/lon, and writes a self-contained
``overlay.html`` (Leaflet 1.9 inlined, Esri WorldImagery satellite tiles inlined
as base64 data-URIs — no CDN at view time when network is available at render).

Why GT is drawn alongside the estimate (beyond the spec's "two polylines"):
  The visual oracle's whole job is to show whether a loop *snaps closed*.  For
  seq 09 (M-007 Finding #12: ZERO loop closures) the estimate must visibly drift
  and fail to return to its start.  That story is only legible against the GT
  loop, so each sequence draws GT (muted, dashed) + aligned estimate (solid).

Georeferencing honesty (carries into the postmortem):
  M-007 fetched no oxts GPS (Trap #2 confirmed), so there is no true heading or
  per-sequence origin.  We anchor BOTH sequences at the published KITTI/Karlsruhe
  origin (49.0069 N, 8.4037 E) with first-frame forward assumed = North and an
  equirectangular tangent-plane projection.  The overlay therefore conveys
  *shape and loop-closure behaviour*, NOT survey-grade absolute placement.

Network honesty (Trap #3):
  Tiles + Leaflet are fetched once at render time and inlined.  If the network is
  unreachable, the script degrades gracefully: it falls back to a live Esri tile
  layer + unpkg Leaflet tags and records ``self_contained=false`` in the HTML
  comment header so the postmortem can report the degraded mode honestly.

Usage:
  python src/render_overlay.py --m007-sandbox ../M-007 --seqs 00,09 \
      --out runs/MEASURED-001/overlay.html
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
import sys
import urllib.request

import numpy as np

# Reuse the numeric oracle's KITTI pose parser so both oracles read poses
# identically (absolute import: src/ is sys.path[0] when run as a script).
from eval_kitti import _kitti_poses_to_se3  # noqa: E402

try:
    from evo.core import sync
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        "FATAL: evo is not importable (%s).  Run `pip install -r requirements.txt`.\n" % exc
    )
    sys.exit(2)

# Published KITTI / Karlsruhe origin (CLAUDE.md Trap #2).  No oxts on disk, so
# this is the only georeferencing anchor available.
ORIGIN_LAT = 49.0069
ORIGIN_LON = 8.4037
EARTH_R = 6378137.0  # WGS84 equatorial radius (m) — fine over a few km.

ASSOC_MAX_DIFF = 0.01  # exact integer-frame association, mirrors eval_kitti.py
LEAFLET_JS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
LEAFLET_CSS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
# Per-sequence identity colour — used for the toggle label + the GT line
# tint, NOT the estimate line (the estimate is error-gradient coloured).
SEQ_COLOURS = {"00": "#2e6fff", "09": "#ff8a1e"}
# GT is a bright-white dashed reference; it gets its own dark casing in JS so
# it stays legible over both light (road) and dark (foliage) satellite areas.
GT_COLOUR = "#ffffff"
FETCH_TIMEOUT = 12  # seconds per network fetch
MAX_TILES_PER_LEVEL = 30  # base-zoom bbox must fit under this
MAX_TILES_TOTAL = 200  # cap across all baked zoom levels

# Error-gradient scale (metres -> colour).  Tied to the mission target
# (ATE <= 27 m): green = on the GT, red = drifted past target.  The colour
# a viewer sees is the per-point ATE contribution, so "where it turns red"
# is literally "where the SLAM drifted off course".
ERROR_SCALE = [
    (3.0, "#2ecc40", "&le; 3 m"),
    (8.0, "#9ad03a", "&le; 8 m"),
    (15.0, "#ffd320", "&le; 15 m"),
    (27.0, "#ff851b", "&le; 27 m (target)"),
    (float("inf"), "#ff4136", "&gt; 27 m drift"),
]


def _error_colour(err_m: float) -> str:
    for thresh, colour, _label in ERROR_SCALE:
        if err_m <= thresh:
            return colour
    return ERROR_SCALE[-1][1]


def _error_runs(latlons: list, errs) -> list:
    """Split a polyline into contiguous same-colour runs by per-point error.

    Each run is one Leaflet polyline; boundary points are shared between
    adjacent runs so there is no visible gap.  Returns few objects (one per
    colour-band crossing) instead of one-per-segment, which keeps the map
    fast and the colour bands crisp.
    """
    runs = []
    cur_colour = None
    cur = []
    for ll, e in zip(latlons, [float(x) for x in errs]):
        c = _error_colour(e)
        if cur_colour is None:
            cur_colour, cur = c, [ll]
        elif c == cur_colour:
            cur.append(ll)
        else:
            cur.append(ll)  # bridge point: close old run AT the boundary
            runs.append({"colour": cur_colour, "pts": cur})
            cur, cur_colour = [ll], c  # new run starts at boundary point
    if cur:
        runs.append({"colour": cur_colour, "pts": cur})
    return runs


# --- trajectory loading + Sim3 alignment (mirror eval_kitti.eval_sequence) ----

def _aligned_local_xyz(sandbox: str, seq: str):
    """Return (gt_east_north, est_east_north, per_point_err) in the GT frame.

    east = KITTI camera +x (right), north = KITTI camera +z (forward).  The
    estimate is Sim3-aligned onto the GT exactly as the numeric oracle does, so
    the drawn drift equals the measured drift.  ``per_point_err`` is the 3D
    Euclidean distance (metres) between each aligned estimate position and the
    associated GT position — this is what the error-gradient colouring reads,
    so the colour a viewer sees IS the per-point ATE contribution.
    """
    est_path = os.path.join(sandbox, "runs", "MEASURED-001", seq, "trajectory.tum")
    gt_path = os.path.join(sandbox, "runs", "data", "kitti", "dataset", "poses", "%s.txt" % seq)
    for p in (est_path, gt_path):
        if not os.path.exists(p):
            raise FileNotFoundError("required input missing: %s" % p)

    traj_est = file_interface.read_tum_trajectory_file(est_path)
    gt_se3 = _kitti_poses_to_se3(gt_path)
    gt_ts = np.arange(len(gt_se3), dtype=float)
    traj_gt = PoseTrajectory3D(poses_se3=gt_se3, timestamps=gt_ts)

    traj_ref, traj_est_sync = sync.associate_trajectories(
        traj_gt, traj_est, max_diff=ASSOC_MAX_DIFF
    )
    traj_est_aligned = copy.deepcopy(traj_est_sync)
    traj_est_aligned.align(traj_ref, correct_scale=True)

    gt_xyz = traj_ref.positions_xyz
    est_xyz = traj_est_aligned.positions_xyz
    gt_en = np.column_stack([gt_xyz[:, 0], gt_xyz[:, 2]])
    est_en = np.column_stack([est_xyz[:, 0], est_xyz[:, 2]])
    err = np.linalg.norm(est_xyz - gt_xyz, axis=1)  # per-point ATE (m)
    return gt_en, est_en, err


def _en_to_latlon(east_north: np.ndarray) -> list:
    """Equirectangular tangent-plane: local (east,north) metres -> [lat,lon]."""
    coslat = math.cos(math.radians(ORIGIN_LAT))
    out = []
    for e, n in east_north:
        lat = ORIGIN_LAT + math.degrees(n / EARTH_R)
        lon = ORIGIN_LON + math.degrees(e / (EARTH_R * coslat))
        out.append([round(lat, 6), round(lon, 6)])
    return out


# --- slippy-map tile maths ----------------------------------------------------

def _deg2tile(lat: float, lon: float, z: int):
    lat_rad = math.radians(lat)
    n = 2 ** z
    xt = int((lon + 180.0) / 360.0 * n)
    yt = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xt, yt


def _tiles_for_bbox(latlons: list, z: int, margin: int = 1):
    """All (x, y) tiles covering the lat/lon bbox at zoom z, with a margin."""
    lats = [p[0] for p in latlons]
    lons = [p[1] for p in latlons]
    x0, y1 = _deg2tile(min(lats), min(lons), z)  # lat_min -> larger y
    x1, y0 = _deg2tile(max(lats), max(lons), z)
    xs = range(min(x0, x1) - margin, max(x0, x1) + margin + 1)
    ys = range(min(y0, y1) - margin, max(y0, y1) + margin + 1)
    return [(x, y) for x in xs for y in ys]


def _pick_base_zoom(latlons: list) -> int:
    """Highest zoom whose bbox (1-tile margin) fits under MAX_TILES_PER_LEVEL."""
    for z in range(18, 10, -1):
        if len(_tiles_for_bbox(latlons, z, 1)) <= MAX_TILES_PER_LEVEL:
            return z
    return 12


def _pick_zooms_and_tiles(latlons: list):
    """Bake THREE zoom levels (base, base-1 for context, base+1 for detail) so
    the viewer can zoom in/out without hitting un-inlined (grey) tiles.

    Returns (zmin, zmax, base, flat_tiles) where flat_tiles is a list of
    (z, x, y).  Inclusion order is base -> base-1 -> base+1 so the most useful
    levels win the MAX_TILES_TOTAL budget if base+1 is large.
    """
    base = _pick_base_zoom(latlons)
    chosen = {}
    total = 0
    for z in (base, base - 1, base + 1):
        if z < 2 or z > 19:
            continue
        tiles = _tiles_for_bbox(latlons, z, 1)
        if z != base and total + len(tiles) > MAX_TILES_TOTAL:
            continue
        chosen[z] = tiles
        total += len(tiles)
    flat = [(z, x, y) for z, ts in chosen.items() for (x, y) in ts]
    zlevels = sorted(chosen.keys())
    return zlevels[0], zlevels[-1], base, flat


def _fetch(url: str, binary: bool = True):
    req = urllib.request.Request(url, headers={"User-Agent": "blueberry-lab/M-008"})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
        data = resp.read()
    return data if binary else data.decode("utf-8")


def _fetch_tiles(tiles: list, tiles_dir: str) -> dict:
    """Fetch + cache + base64-inline Esri tiles.  Returns {'z/x/y': dataURI}.

    Raises on the first failure so the caller can fall back to a live layer.
    """
    os.makedirs(tiles_dir, exist_ok=True)
    inlined = {}
    for z, x, y in tiles:
        cache = os.path.join(tiles_dir, "%d_%d_%d.jpg" % (z, x, y))
        if os.path.exists(cache) and os.path.getsize(cache) > 0:
            with open(cache, "rb") as fh:
                blob = fh.read()
        else:
            blob = _fetch(ESRI_TILE_URL.format(z=z, x=x, y=y), binary=True)
            with open(cache, "wb") as fh:
                fh.write(blob)
        b64 = base64.b64encode(blob).decode("ascii")
        inlined["%d/%d/%d" % (z, x, y)] = "data:image/jpeg;base64," + b64
    return inlined


# --- HTML assembly ------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<!-- M-008 trajectory overlay | self_contained=%%SELF_CONTAINED%% |
     georef: Karlsruhe origin (49.0069N, 8.4037E), heading assumed North,
     equirectangular tangent plane.  NO oxts GPS (M-007 Trap #2) -> shape &
     loop-closure are meaningful, absolute placement is illustrative only. -->
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>M-008 — DPV-SLAM++ KITTI trajectories (aerial overlay)</title>
<style>%%LEAFLET_CSS%%</style>
<style>
  html,body{margin:0;height:100%%;font-family:system-ui,sans-serif}
  /* Dark map background so any area without an inlined tile reads as
     intentional negative space, not a broken/grey gap. */
  #map{position:absolute;top:0;bottom:0;left:0;right:0;background:#0b0e14}
  /* Shared dark-translucent card look for both top-right panels. */
  .panel{position:absolute;z-index:1000;right:12px;background:rgba(20,20,28,.86);
    color:#f2f2f2;padding:10px 13px;border-radius:8px;font-size:12px;line-height:1.5;
    box-shadow:0 2px 10px rgba(0,0,0,.4);max-width:300px}
  /* The view-toggle panel is stacked above the metrics legend. */
  .controls{top:12px}
  .controls b{font-size:13px}
  .controls label{display:block;cursor:pointer;padding:2px 0;user-select:none}
  .controls input[type=radio]{margin-right:6px;vertical-align:middle}
  /* Legend sits below controls; top offset is set dynamically once
     controls render so we don't have to guess a pixel height. */
  .legend{top:170px}
  .legend b{font-size:13px}
  .sw{display:inline-block;width:22px;height:0;border-top-width:3px;border-top-style:solid;
    vertical-align:middle;margin-right:6px}
  .note{margin-top:7px;color:#b9c0cc;font-size:11px}
  /* Error-gradient colour scale (estimate line colour = per-point ATE). */
  .scale{margin-top:8px;padding-top:7px;border-top:1px solid rgba(255,255,255,.15)}
  .scale .row{display:flex;align-items:center;gap:6px;margin:2px 0}
  .scale .chip{display:inline-block;width:22px;height:9px;border-radius:2px;flex:0 0 auto}
</style>
</head>
<body>
<div id="map"></div>
<div class="panel controls" id="controls">
  <b>View</b><br/>
  <label><input type="radio" name="mode" value="all" checked> All</label>
  <label><input type="radio" name="mode" value="gt"> Ground truth only</label>
  %%SEQ_RADIOS%%
</div>
<div class="panel legend" id="legend">
  <b>M-008 · DPV-SLAM++ on KITTI</b><br/>
  %%LEGEND_ROWS%%
  %%SCALE_LEGEND%%
  <div class="note">Estimate line is coloured by its distance from ground
  truth (the per-point error) — green = on course, red = drifted.
  GT shown as a faint dashed reference. ●&nbsp;start ●&nbsp;end. Anchored at
  KITTI/Karlsruhe origin, heading assumed N — shape &amp; loop-closure are
  meaningful, absolute placement is illustrative (no oxts GPS).</div>
</div>
<script>%%LEAFLET_JS%%</script>
<script>
var TILES = %%TILES_JSON%%;
var TILE_URL = %%TILE_URL_JSON%%;
var SELF = %%SELF_CONTAINED_JS%%;
var SERIES = %%SERIES_JSON%%;
var ZMIN = %%ZMIN%%;
var ZMAX = %%ZMAX%%;

// When self-contained, clamp zoom to the levels we actually baked so the
// user can never zoom into an un-inlined (grey) level.  Live-layer
// fallback keeps the full range.
var mapOpts = {zoomControl:true, attributionControl:false};
if (SELF) { mapOpts.minZoom = ZMIN; mapOpts.maxZoom = ZMAX; }
var map = L.map('map', mapOpts);

if (SELF) {
  var Inlined = L.GridLayer.extend({
    createTile: function(coords){
      var img = document.createElement('img');
      img.style.width = img.style.height = '256px';
      var key = coords.z + '/' + coords.x + '/' + coords.y;
      if (TILES[key]) {
        img.src = TILES[key];
      } else {
        // No inlined tile here — hide rather than show a broken-image icon
        // so uncovered edges read as the dark map background.
        img.style.visibility = 'hidden';
      }
      return img;
    }
  });
  new Inlined({minZoom:ZMIN, maxZoom:ZMAX}).addTo(map);
} else {
  L.tileLayer(TILE_URL, {maxZoom:19}).addTo(map);
}

// Build per-sequence layer groups so the view toggle can show/hide
// independently.  Each seq owns: a faint GT reference line + a dark
// "casing" under the estimate + the error-gradient run segments + start
// and end markers.  Flat arrays (gtLayers / estLayers / markerLayers) let
// "GT only" be one pass.
var gtLayers = [];
var estLayers = [];
var markerLayers = [];
var perSeqLayers = {};
var fullBounds = [];

SERIES.forEach(function(s){
  // GT: bright-white DASHED reference with its OWN dark casing so it is
  // legible over any satellite background.  (Earlier near-white + 0.5
  // opacity + no casing made it invisible — fixed.)  Two stacked
  // polylines: a solid dark halo, then the white dashes on top.
  var gtCasing = L.polyline(s.gt, {color:'#0c0f16', weight:5, opacity:.6,
    lineCap:'round', lineJoin:'round'});
  var gtLine = L.polyline(s.gt, {color:'%%GT_COLOUR%%', weight:3,
    dashArray:'6,6', opacity:.95});
  // Casing: one dark line under the whole estimate so the bright gradient
  // pops against busy satellite imagery and against the other sequence.
  var casing = L.polyline(s.est, {color:'#0c0f16', weight:7, opacity:.55,
    lineCap:'round', lineJoin:'round'});
  // Error-gradient: one polyline per contiguous colour band.
  var runLines = s.runs.map(function(r){
    return L.polyline(r.pts, {color:r.colour, weight:4, opacity:.97,
      lineCap:'round', lineJoin:'round'});
  });
  var a = s.est[0], b = s.est[s.est.length-1];
  var startM = L.circleMarker(a, {radius:6, color:'#ffffff', weight:2,
    fillColor:'#13c26b', fillOpacity:1}).bindTooltip('seq '+s.seq+' start');
  var endM = L.circleMarker(b, {radius:6, color:'#ffffff', weight:2,
    fillColor:'#ff3b3b', fillOpacity:1})
    .bindTooltip('seq '+s.seq+' end (drifted '+s.est_gap_m.toFixed(1)+' m from start)');

  var estGroup = [casing].concat(runLines);
  // GT group = dark halo first, then white dashes on top.
  var gtGroup = [gtCasing, gtLine];
  gtGroup.forEach(function(l){ gtLayers.push(l); });
  estGroup.forEach(function(l){ estLayers.push(l); });
  markerLayers.push(startM, endM);
  perSeqLayers[s.seq] = gtGroup.concat(estGroup, [startM, endM]);
  s.est.forEach(function(p){fullBounds.push(p);});
  s.gt.forEach(function(p){fullBounds.push(p);});
});

// Draw order matters: GT underneath, then casings, then gradient runs,
// then markers on top.  allLayers concatenates in that order.
var allLayers = gtLayers.concat(estLayers, markerLayers);

function visibleBounds(layers) {
  var b = [];
  layers.forEach(function(l){
    if (typeof l.getLatLngs === 'function') {
      l.getLatLngs().forEach(function(p){ b.push([p.lat, p.lng]); });
    }
  });
  return b;
}

function setVisibility(visible) {
  allLayers.forEach(function(l){ if (map.hasLayer(l)) map.removeLayer(l); });
  visible.forEach(function(l){ map.addLayer(l); });
  var b = visibleBounds(visible);
  if (b.length) map.fitBounds(b, {padding:[40,40]});
}

function applyMode(mode) {
  if (mode === 'all') {
    setVisibility(allLayers);
  } else if (mode === 'gt') {
    setVisibility(gtLayers);
  } else if (mode.indexOf('seq:') === 0) {
    setVisibility(perSeqLayers[mode.slice(4)] || []);
  }
}

// Initial render: All (default radio is "all").
setVisibility(allLayers);

// Constrain panning to the data footprint (+ margin) so the user can't
// drift off into the dark void where no tiles exist.
if (fullBounds.length) {
  map.setMaxBounds(L.latLngBounds(fullBounds).pad(0.4));
  map.options.maxBoundsViscosity = 0.7;
}

// Wire the radio toggle.
document.querySelectorAll('input[name="mode"]').forEach(function(el){
  el.addEventListener('change', function(){ applyMode(this.value); });
});

// Position the legend just below the controls card so the two never
// overlap even if the seq list grows (M-009+ may evaluate 4+ seqs).
window.addEventListener('load', function(){
  var c = document.getElementById('controls');
  var l = document.getElementById('legend');
  if (c && l) l.style.top = (c.offsetTop + c.offsetHeight + 8) + 'px';
});
</script>
</body>
</html>
"""


def _legend_rows(series: list) -> str:
    rows = []
    for s in series:
        rows.append(
            'seq %s &middot; ATE %.1f m &middot; end-gap %.1f m<br/>'
            % (s["seq"], s["ate_rmse_m"], s["est_gap_m"])
        )
    rows.append(
        '<span class="sw" style="border-top-color:%s;border-top-style:dashed"></span>'
        'ground truth<br/>' % GT_COLOUR
    )
    return "".join(rows)


def _scale_legend() -> str:
    """Render the error-gradient colour scale as labelled chips."""
    rows = ['<div class="scale"><b>estimate error vs GT</b>']
    for _thresh, colour, label in ERROR_SCALE:
        rows.append(
            '<div class="row"><span class="chip" style="background:%s"></span>%s</div>'
            % (colour, label)
        )
    rows.append("</div>")
    return "".join(rows)


def _seq_radios(series: list) -> str:
    """One radio option per sequence — value 'seq:<id>' is handled in JS."""
    rows = []
    for s in series:
        rows.append(
            '<label><input type="radio" name="mode" value="seq:%s"> seq %s only</label>'
            % (s["seq"], s["seq"])
        )
    return "".join(rows)


def _load_measured_ates(out_dir: str) -> dict:
    """Best-effort: lift per-seq ATE from the numeric oracle's metrics.json for the legend."""
    ates = {}
    mpath = os.path.join(out_dir, "metrics.json")
    if os.path.exists(mpath):
        try:
            with open(mpath, "r") as fh:
                data = json.load(fh)
            for row in data.get("sequences", []):
                ates[row["sequence"]] = float(row.get("ate_rmse_m", float("nan")))
        except (json.JSONDecodeError, KeyError, ValueError):
            pass
    return ates


def main() -> int:
    ap = argparse.ArgumentParser(description="M-008 aerial trajectory overlay renderer")
    ap.add_argument("--m007-sandbox", default="../M-007")
    ap.add_argument("--seqs", default="00,09")
    ap.add_argument("--out", default="runs/MEASURED-001/overlay.html")
    ap.add_argument("--no-network", action="store_true",
                    help="skip all fetching; emit a live-layer (non-self-contained) overlay")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    measured_ates = _load_measured_ates(out_dir)

    series = []
    all_latlons = []
    for seq in seqs:
        gt_en, est_en, err = _aligned_local_xyz(args.m007_sandbox, seq)
        gt_ll = _en_to_latlon(gt_en)
        est_ll = _en_to_latlon(est_en)
        all_latlons.extend(gt_ll)
        all_latlons.extend(est_ll)
        est_gap = float(np.linalg.norm(est_en[-1] - est_en[0]))
        series.append({
            "seq": seq,
            "colour": SEQ_COLOURS.get(seq, "#9b59ff"),
            "gt": gt_ll,
            "est": est_ll,
            "runs": _error_runs(est_ll, err),
            "est_gap_m": round(est_gap, 2),
            "ate_rmse_m": round(measured_ates.get(seq, float("nan")), 2),
        })

    # Tiles + Leaflet: fetch once and inline; degrade gracefully on any failure.
    self_contained = True
    tiles_inlined = {}
    leaflet_js = leaflet_css = ""
    zmin, zmax = 0, 19  # live-layer fallback range; overwritten when self-contained
    if args.no_network:
        self_contained = False
    else:
        try:
            leaflet_js = _fetch(LEAFLET_JS_URL, binary=False)
            leaflet_css = _fetch(LEAFLET_CSS_URL, binary=False)
            zmin, zmax, base, tiles = _pick_zooms_and_tiles(all_latlons)
            tiles_inlined = _fetch_tiles(tiles, os.path.join(out_dir, "tiles"))
            sys.stderr.write("inlined %d Esri tiles across zoom %d-%d (base %d) + Leaflet 1.9.4\n"
                             % (len(tiles_inlined), zmin, zmax, base))
        except Exception as exc:  # noqa: BLE001 - any network failure -> degrade
            self_contained = False
            zmin, zmax = 0, 19
            sys.stderr.write("network fetch failed (%s); falling back to live layers "
                             "(Trap #3 degraded mode)\n" % exc)

    if not self_contained:
        # Live-layer fallback: reference Leaflet from unpkg + Esri tile URL at view time.
        leaflet_css = '@import url("%s");' % LEAFLET_CSS_URL
        leaflet_js = ('var s=document.createElement("script");s.src="%s";'
                      'document.head.appendChild(s);' % LEAFLET_JS_URL)
        # The fallback can't run inline Leaflet synchronously; emit a CDN <script> instead.

    html = _HTML_TEMPLATE
    replacements = {
        "%%SELF_CONTAINED%%": "true" if self_contained else "false",
        "%%SELF_CONTAINED_JS%%": "true" if self_contained else "false",
        "%%LEAFLET_CSS%%": leaflet_css,
        "%%LEAFLET_JS%%": leaflet_js if self_contained else "",
        "%%TILES_JSON%%": json.dumps(tiles_inlined),
        "%%TILE_URL_JSON%%": json.dumps(ESRI_TILE_URL),
        "%%SERIES_JSON%%": json.dumps(series),
        "%%LEGEND_ROWS%%": _legend_rows(series),
        "%%SCALE_LEGEND%%": _scale_legend(),
        "%%SEQ_RADIOS%%": _seq_radios(series),
        "%%GT_COLOUR%%": GT_COLOUR,
        "%%ZMIN%%": str(zmin),
        "%%ZMAX%%": str(zmax),
    }
    for k, v in replacements.items():
        html = html.replace(k, v)

    if not self_contained:
        # Pull Leaflet from a CDN <script> tag (needs network at view time).
        html = html.replace(
            "<title>",
            '<link rel="stylesheet" href="%s"/>\n<script src="%s"></script>\n<title>'
            % (LEAFLET_CSS_URL, LEAFLET_JS_URL),
            1,
        )

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    sys.stderr.write("wrote %s (%d bytes, self_contained=%s)\n"
                     % (args.out, os.path.getsize(args.out), self_contained))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
