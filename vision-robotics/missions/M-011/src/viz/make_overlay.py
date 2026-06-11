#!/usr/bin/env python3
"""M-011 visual oracle (results figure) — render the pose-AUC win as a
self-contained HTML/SVG, no external deps, no images required.

WHY THIS EXISTS / WHAT IT IS NOT
--------------------------------
The mission spec asked for an epipolar/correspondence overlay (baseline vs ours
on real image pairs) so a human can SEE the geometry tighten. The budget-pressed
run skipped it — it is the one outstanding deliverable (see POSTMORTEM.md). This
script delivers the *other* honest visual oracle that needs no pixels: the
canonical pose-AUC results figure. It shows, at a glance, that the lab-made
differentiable IRLS solver beats cv2-RANSAC at AUC@5/10/20 on the full
MegaDepth-1500, and the per-pair outcome breakdown that keeps the +0.0279 honest
(a minority of pairs move; most are unchanged).

The numbers are the COMMITTED, verified full-1500 values (scorecard.json +
commit a0277e3 + POSTMORTEM.md) — NOT re-read from runs/MEASURED-001/metrics.json,
which is malformed (a docker CUDA banner prefix + duplicate baseline/ours blocks
from the tiny and full runs written to one file; a greedy parse returns the tiny
numbers). They are hard-coded here so the figure cannot drift from the audited
result. Re-run: `python src/viz/make_overlay.py` -> runs/MEASURED-001/overlay.html
"""
from __future__ import annotations

import os

# --- COMMITTED full-1500 result (do not edit without re-auditing the run) -----
AUC = [
    # (threshold label, baseline, ours)
    ("AUC@5°",  0.42910, 0.45696),
    ("AUC@10°", 0.61282, 0.63060),
    ("AUC@20°", 0.76032, 0.77009),
]
PER_PAIR = {"better": 228, "worse": 42, "equal": 1230, "total": 1500}
DIFF_OK = True
N_GRAD = 1500
BASELINE_NAME = "cv2-RANSAC + recoverPose (external)"
OURS_NAME = "differentiable IRLS essential (ours)"

COL_BASE = "#7b8794"   # muted grey-blue = the external baseline
COL_OURS = "#2ecc71"   # green = the lab win
COL_BG = "#0b0e14"
COL_PANEL = "#141820"
COL_TEXT = "#e8edf4"
COL_MUTE = "#9aa6b5"
COL_WORSE = "#ff6b6b"
COL_EQUAL = "#39414f"


def _bars_svg() -> str:
    """Grouped AUC bars: baseline vs ours at 3 thresholds."""
    W, H = 640, 380
    pad_l, pad_b, pad_t = 56, 54, 28
    plot_h = H - pad_b - pad_t
    y0 = H - pad_b
    ymax = 0.85  # a touch above the tallest bar (0.77)

    def py(v):
        return y0 - (v / ymax) * plot_h

    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">']
    # y gridlines + labels
    for gv in (0.0, 0.2, 0.4, 0.6, 0.8):
        gy = py(gv)
        s.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{W-16}" y2="{gy:.1f}" stroke="#222b38" stroke-width="1"/>')
        s.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" fill="{COL_MUTE}" font-size="11" text-anchor="end">{gv:.1f}</text>')

    group_w = (W - pad_l - 24) / len(AUC)
    bw = 46
    for i, (label, base, ours) in enumerate(AUC):
        cx = pad_l + group_w * i + group_w / 2
        xb = cx - bw - 4
        xo = cx + 4
        # baseline bar
        s.append(f'<rect x="{xb:.1f}" y="{py(base):.1f}" width="{bw}" height="{(y0-py(base)):.1f}" fill="{COL_BASE}" rx="3"/>')
        s.append(f'<text x="{xb+bw/2:.1f}" y="{py(base)-6:.1f}" fill="{COL_MUTE}" font-size="11" text-anchor="middle">{base:.3f}</text>')
        # ours bar
        s.append(f'<rect x="{xo:.1f}" y="{py(ours):.1f}" width="{bw}" height="{(y0-py(ours)):.1f}" fill="{COL_OURS}" rx="3"/>')
        s.append(f'<text x="{xo+bw/2:.1f}" y="{py(ours)-6:.1f}" fill="{COL_OURS}" font-size="11" font-weight="600" text-anchor="middle">{ours:.3f}</text>')
        # gain pill above the group
        gain = ours - base
        gy = min(py(base), py(ours)) - 22
        s.append(f'<text x="{cx:.1f}" y="{gy:.1f}" fill="{COL_OURS}" font-size="12" font-weight="700" text-anchor="middle">+{gain:.4f}</text>')
        # x label
        s.append(f'<text x="{cx:.1f}" y="{y0+20:.1f}" fill="{COL_TEXT}" font-size="13" text-anchor="middle">{label}</text>')

    s.append(f'<text x="{pad_l-40}" y="{pad_t-10}" fill="{COL_MUTE}" font-size="11">pose AUC (higher = better)</text>')
    s.append("</svg>")
    return "".join(s)


def _perpair_svg() -> str:
    """Per-pair outcome bar: better / worse / unchanged of 1500."""
    W, H = 640, 96
    pad_l = 56
    bar_w = W - pad_l - 24
    y = 30
    bh = 30
    n = PER_PAIR["total"]
    segs = [
        ("better", PER_PAIR["better"], COL_OURS),
        ("worse", PER_PAIR["worse"], COL_WORSE),
        ("unchanged", PER_PAIR["equal"], COL_EQUAL),
    ]
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif">']
    x = pad_l
    for name, cnt, col in segs:
        w = bar_w * cnt / n
        s.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bh}" fill="{col}"/>')
        if w > 36:
            s.append(f'<text x="{x+w/2:.1f}" y="{y+bh/2+4:.1f}" fill="#0b0e14" font-size="11" font-weight="700" text-anchor="middle">{cnt}</text>')
        x += w
    s.append(f'<text x="{pad_l}" y="{y-8}" fill="{COL_MUTE}" font-size="11">per-pair outcome (ours vs baseline, n={n})</text>')
    # legend
    lx = pad_l
    for name, cnt, col in segs:
        s.append(f'<rect x="{lx}" y="{y+bh+12}" width="11" height="11" fill="{col}" rx="2"/>')
        s.append(f'<text x="{lx+16}" y="{y+bh+22}" fill="{COL_TEXT}" font-size="11">{name} {cnt}</text>')
        lx += 130
    s.append("</svg>")
    return "".join(s)


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>M-011 — differentiable pose refinement vs RANSAC (MegaDepth-1500)</title>
<style>
  html,body{{margin:0;background:{bg};color:{text};font-family:system-ui,sans-serif}}
  .wrap{{max-width:720px;margin:0 auto;padding:22px}}
  h1{{font-size:18px;margin:0 0 2px}}
  .sub{{color:{mute};font-size:13px;margin:0 0 18px}}
  .panel{{background:{panel};border-radius:10px;padding:16px 18px;margin:14px 0;
    box-shadow:0 2px 10px rgba(0,0,0,.35)}}
  .head{{display:flex;gap:16px;align-items:center;margin-bottom:8px}}
  .sw{{display:inline-block;width:13px;height:13px;border-radius:3px;vertical-align:middle;margin-right:6px}}
  .legend span{{font-size:12px;color:{text};margin-right:14px}}
  .verdict{{font-size:14px;font-weight:700;color:{ours}}}
  .note{{color:{mute};font-size:12px;line-height:1.55;margin-top:10px}}
  .kbd{{background:#1c2430;border-radius:4px;padding:1px 6px;font-size:11px;color:{text}}}
</style></head>
<body><div class="wrap">
  <h1>M-011 · differentiable robust pose vs cv2-RANSAC</h1>
  <p class="sub">Full MegaDepth-1500 · identical frozen SuperPoint+LightGlue
  correspondences · RANSAC seed 0 · apples-to-apples</p>

  <div class="panel">
    <div class="head legend">
      <span class="verdict">WIN at all thresholds</span>
      <span><i class="sw" style="background:{base}"></i>{bname}</span>
      <span><i class="sw" style="background:{ours}"></i>{oname}</span>
    </div>
    {bars}
  </div>

  <div class="panel">
    {perpair}
    <p class="note">The headline gain is real but <b>modest and concentrated</b>:
    of 1500 pairs the solver improves {better}, hurts {worse}, and leaves
    {equal} unchanged (the soft IRLS reweighting keeps-best back to the RANSAC
    estimate on most pairs). A {better}-vs-{worse} margin is well above the
    one-or-two-lucky-pair noise floor.</p>
  </div>

  <p class="note">
  <b>differentiable_ok:</b> true ({ngrad}/1500 pairs — torch.autograd.grad
  finite end-to-end through the pose estimate). This is the lab's
  <b>first beat of an external baseline</b> (research-altitude Rung 3): the
  M-002/004 implicit-differentiation engine generalized to two-view relative pose.
  <br/><br/>
  <b>What this figure is NOT:</b> the spec also asked for an epipolar /
  correspondence overlay on real image pairs (to <i>see</i> the geometry tighten).
  That needs the MegaDepth images re-fetched and is still outstanding — this
  is the results-AUC oracle, not the geometry oracle.
  Regenerate: <span class="kbd">python src/viz/make_overlay.py</span>.
  Numbers are the committed full-1500 values (scorecard.json / commit a0277e3),
  not re-read from the banner-contaminated metrics.json.
  </p>
</div></body></html>
"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, "..", "..", "runs", "MEASURED-001"))
    os.makedirs(out_dir, exist_ok=True)
    html = HTML.format(
        bg=COL_BG, panel=COL_PANEL, text=COL_TEXT, mute=COL_MUTE,
        base=COL_BASE, ours=COL_OURS,
        bname=BASELINE_NAME, oname=OURS_NAME,
        bars=_bars_svg(), perpair=_perpair_svg(),
        better=PER_PAIR["better"], worse=PER_PAIR["worse"], equal=PER_PAIR["equal"],
        ngrad=N_GRAD,
    )
    out = os.path.join(out_dir, "overlay.html")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
