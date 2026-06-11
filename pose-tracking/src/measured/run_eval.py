"""nuscenes-devkit TrackingEval on the tracks.json from run_tracking.py.

Run inside container:
    python algorithm/pose-tracking/src/measured/run_eval.py \
        --tracks runs/MEASURED-001/tracks.json \
        --data /data --version v1.0-mini --split val \
        --metrics-out runs/MEASURED-001/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from nuscenes import NuScenes
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
except ImportError as exc:  # pragma: no cover
    print(f"[run_eval] missing runtime deps: {exc}", file=sys.stderr)
    if "--help" not in sys.argv and "-h" not in sys.argv:
        sys.exit(127)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="nuScenes TrackingEval")
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--split", default="val")  # nuscenes-devkit understands "mini_val" via TrackingEval
    p.add_argument("--metrics-out", type=Path, required=True)
    p.add_argument("--eval-set", default="mini_val",
                   help="TrackingEval split key.  v1.0-mini -> 'mini_val'.")
    args = p.parse_args(argv)

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)

    cfg = config_factory("tracking_nips_2019")
    nusc = NuScenes(version=args.version, dataroot=str(args.data / args.version), verbose=False)
    out_dir = args.metrics_out.parent / "_trackingeval_workdir"
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = TrackingEval(
        config=cfg,
        result_path=str(args.tracks),
        eval_set=args.eval_set,
        output_dir=str(out_dir),
        nusc_version=args.version,
        nusc_dataroot=str(args.data / args.version),
        verbose=True,
    )
    # TrackingEval.main() writes `metrics_summary.json` to the output_dir;
    # its return-value tuple shape drifts across versions, so we read disk.
    evaluator.main(render_curves=False)

    summary_path = out_dir / "metrics_summary.json"
    raw = json.loads(summary_path.read_text())

    def _scalar(key: str) -> float:
        v = raw.get(key)
        try:
            return float(v) if v is not None and v == v else 0.0  # NaN-safe
        except (TypeError, ValueError):
            return 0.0

    label_metrics = raw.get("label_metrics", {}) or {}
    per_class_keys = (label_metrics.get("amota") or {}).keys()

    summary = {
        "AMOTA": _scalar("amota"),
        "AMOTP": _scalar("amotp"),
        "RECALL": _scalar("recall"),
        "MOTAR": _scalar("motar"),
        "MOTA": _scalar("mota"),
        "MOTP": _scalar("motp"),
        "IDS": int(_scalar("ids")),
        "FRAG": int(_scalar("frag")),
        "TP": int(_scalar("tp")),
        "FP": int(_scalar("fp")),
        "FN": int(_scalar("fn")),
        "MT": int(_scalar("mt")),
        "ML": int(_scalar("ml")),
        "per_class": {
            cls: {
                "AMOTA": (lambda x: x if x == x else None)(
                    (label_metrics.get("amota") or {}).get(cls)),
                "AMOTP": (lambda x: x if x == x else None)(
                    (label_metrics.get("amotp") or {}).get(cls)),
                "RECALL": (lambda x: x if x == x else None)(
                    (label_metrics.get("recall") or {}).get(cls)),
            }
            for cls in per_class_keys
        },
        "eval_set": args.eval_set,
        "_raw_summary_path": str(summary_path),
    }

    args.metrics_out.write_text(json.dumps(summary, indent=2))
    print(f"[done] AMOTA={summary['AMOTA']:.4f}  AMOTP={summary['AMOTP']:.4f}  IDS={summary['IDS']}")
    print(f"       wrote {args.metrics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
