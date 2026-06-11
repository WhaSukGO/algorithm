"""SimpleITK-vs-our oracle for the image-registration pillar.

Invoked from the pillar `Makefile` as ``make eval MISSION=M-002`` which
expands to:

    python tests/eval_vs_simpleitk.py --mission M-002 --data data/ --strict --json

For each fixture in ``data/MANIFEST.json``:

1. Load ``fixed.npy`` and ``moving.npy``.
2. Import ``our_register`` from
   ``algorithm/image-registration/missions/<MISSION>/src/register.py``.
   If the import fails, that fixture is recorded as ``implementation_missing``
   and the oracle still runs the SimpleITK side so we know the baseline.
3. Run ``our_register(moving, fixed, model=...)`` and compute the warped
   image's RMSE against ``fixed``.
4. Run a matching SimpleITK reference registration to get the oracle's
   ``oracle_rmse``.
5. Check end-to-end differentiability via ``torch.autograd.grad``.

Pass criteria (enforced under ``--strict``):

* ``max(our_rmse) <= 1.1 * max(oracle_rmse) + 1e-4``
* ``differentiable_ok`` is True on every fixture

Exit codes:

* 0 -- pass
* 1 -- our_register exists but failed the gate
* 2 -- implementation not ready (one or more fixtures missing our_register)
* 3 -- internal error (bad MANIFEST, etc.)

This script is the SOLE production-path user of SimpleITK in the
image-registration pillar; the sandbox `src/` must NOT import sitk.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[3]  # blueberry/
PILLAR_ROOT = Path(__file__).resolve().parents[1]  # algorithm/image-registration/

# SimpleITK's Mattes-MI metric draws a RANDOM voxel sample; pin its seed so the
# oracle is byte-for-byte deterministic (goal.oracle.deterministic == true /
# v3-C). Without an explicit seed SimpleITK uses a wall-clock seed and the
# T1<->T2 oracle RMSE would jitter run-to-run -- exactly the flakiness v3-C
# forbids. Reuses the pillar-wide BLUEBERRY_SEED (default 42).
SITK_SAMPLING_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rmse_image(a: np.ndarray, b: np.ndarray) -> float:
    """Image-intensity RMSE in [0, 1] space."""
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def _save_png(arr: np.ndarray, path: Path) -> None:
    """Persist a float32 [0, 1] image as 8-bit grayscale PNG.

    Used by --save-images so the frontend's RegistrationBeforeAfter
    component can render the moving/our_warped/oracle_warped/fixed
    quadruple.  Best-effort -- a failure here must NOT fail the eval.
    """
    try:
        from PIL import Image  # local import: only needed for --save-images
        path.parent.mkdir(parents=True, exist_ok=True)
        clipped = np.clip(arr.astype(np.float32), 0.0, 1.0)
        u8 = (clipped * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(u8, mode="L").save(path)
    except Exception as e:
        # Don't crash the oracle for a PNG IO problem; just warn.
        print(f"WARN: failed to save {path}: {type(e).__name__}: {e}", file=sys.stderr)


def _save_diff_png(a: np.ndarray, b: np.ndarray, path: Path,
                   vmax: float | None = None) -> None:
    """Persist |a - b| as an RGB heatmap PNG (matplotlib 'hot' colormap).

    Used by --save-images so the frontend shows residual misalignment
    visually: bright (yellow/white) = large pixel disagreement, dark
    (black/red) = good alignment.  ``vmax`` lets callers share a common
    scale across before/after pairs of the same fixture so the diff bar
    is comparable; if None, uses each diff's own max.
    """
    try:
        from PIL import Image
        try:
            from matplotlib import colormaps
            cmap = colormaps["hot"]
        except Exception:
            from matplotlib.cm import get_cmap
            cmap = get_cmap("hot")
        path.parent.mkdir(parents=True, exist_ok=True)
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        peak = float(vmax) if vmax is not None and vmax > 0 else float(diff.max())
        if peak <= 0.0:
            norm = np.zeros_like(diff)
        else:
            norm = np.clip(diff / peak, 0.0, 1.0)
        rgba = cmap(norm)  # (H, W, 4) float in [0, 1]
        rgb = (rgba[..., :3] * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(rgb, mode="RGB").save(path)
    except Exception as e:
        print(f"WARN: failed to save diff {path}: {type(e).__name__}: {e}", file=sys.stderr)


def _load_pair(data_root: Path, entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fixed = np.load(data_root / entry["fixed"]).astype(np.float32)
    moving = np.load(data_root / entry["moving"]).astype(np.float32)
    with (data_root / entry["meta"]).open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return fixed, moving, meta


def _import_our_register(mission: str) -> Callable | None:
    """Best-effort import of ``our_register`` from the mission sandbox.

    Path priority on ``sys.path`` (ahead of stdlib + site-packages):

      1. ``missions/<MISSION>/src/`` — the mission's own code wins.
      2. ``algorithm/image-registration/shared/`` — extracted stable helpers
         (warp, pyramid, regularizers, similarity).  Mission can shadow
         any of these by writing its own ``src/<name>.py``.

    Returns the callable, or None if the sandbox isn't ready yet (so the
    oracle can still run the SimpleITK side and report a baseline).
    """
    src_dir = REPO_ROOT / "algorithm" / "image-registration" / "missions" / mission / "src"
    shared_dir = REPO_ROOT / "algorithm" / "image-registration" / "shared"
    register_py = src_dir / "register.py"
    if not register_py.exists():
        return None
    # Order matters: insert(0) prepends, so the LAST insert wins on lookup.
    # We want src/ first, then shared/ -> insert shared first, then src.
    if shared_dir.is_dir():
        sys.path.insert(0, str(shared_dir))
    sys.path.insert(0, str(src_dir))
    try:
        # If a previous run cached older versions, drop them so subsequent
        # imports re-read disk.  Be conservative: only modules the mission
        # plausibly owns.
        for name in (
            "register", "warp", "pyramid", "regularizers", "similarity",
            "iclk", "implicit_diff", "similarity_mind",
        ):
            if name in sys.modules:
                del sys.modules[name]
        mod = importlib.import_module("register")
        fn = getattr(mod, "our_register", None)
        if fn is None:
            return None
        return fn
    except Exception:
        # Don't crash the oracle; let the per-fixture report capture the error.
        traceback.print_exc(file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# our_register driver
# ---------------------------------------------------------------------------

def _run_ours(register_fn: Callable,
              moving_np: np.ndarray, fixed_np: np.ndarray,
              model: str,
              similarity: str = "ssd",
              save_warped_to: Path | None = None) -> dict[str, Any]:
    """Call ``our_register`` and return per-fixture metrics.

    Expected signature:
        our_register(moving: Tensor(1,1,H,W), fixed: Tensor(1,1,H,W), model: str)
            -> (params: dict[str, Tensor], warped: Tensor(1,1,H,W))

    Optionally ``our_register(..., similarity='ssd'|'ncc')`` -- passed only when
    the callee declares that keyword, so the oracle stays usable by missions
    whose ``our_register`` predates the selector. ``similarity='ncc'`` is sent
    for the fixtures SimpleITK scores with correlation (the intensity-biased
    brain MRI), keeping the two sides on the *same* metric (CLAUDE.md "looks
    right": an apples-to-apples comparison).

    Differentiability contract (M-002 hard constraint "torch.autograd.grad must
    succeed end-to-end"): the converged transform is made differentiable
    *w.r.t. the input image* by the Step 9 DEQ implicit-diff wrapper -- the
    inner solver runs detached under ``no_grad``. So the moving image is fed in
    with ``requires_grad=True`` and the gate backprops the photometric loss to
    it (which routes through the implicit-function-theorem VJP) as well as to
    any returned params that carry grad. Probing only the params -- with a
    no-grad input -- would never exercise the implicit machinery and, because
    the wrapper is a no-op when no input needs grad, would always see detached
    params; that was a latent bug in the gate.
    """
    fixed_t = torch.from_numpy(fixed_np).unsqueeze(0).unsqueeze(0)
    # requires_grad on the moving image: this is what the implicit-diff VJP is
    # taken with respect to, and it makes the returned params carry grad too.
    moving_t = torch.from_numpy(moving_np).unsqueeze(0).unsqueeze(0).requires_grad_(True)
    record: dict[str, Any] = {
        "ours_error": None,
        "our_rmse": None,
        "forward_ms": None,
        "backward_ms": None,
        "differentiable_ok": False,
        "differentiable_reason": "not_attempted",
        "similarity": similarity,
        "params_l2": None,
    }

    # Pass `similarity` only if our_register accepts it (pillar-shared oracle).
    call_kwargs: dict[str, Any] = {"model": model}
    try:
        if "similarity" in inspect.signature(register_fn).parameters:
            call_kwargs["similarity"] = similarity
        else:
            record["similarity"] = "ssd (selector not supported by our_register)"
    except (TypeError, ValueError):
        pass

    try:
        t0 = time.perf_counter()
        params, warped = register_fn(moving_t, fixed_t, **call_kwargs)
        record["forward_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    except Exception as e:
        record["ours_error"] = f"{type(e).__name__}: {e}"
        return record

    # Image-RMSE in [0, 1].
    warped_np = warped.detach().cpu().numpy().squeeze()
    record["our_rmse"] = _rmse_image(warped_np, fixed_np)
    record["_warped_np"] = warped_np  # private, stripped before JSON emit
    if save_warped_to is not None:
        _save_png(warped_np, save_warped_to)

    # params_l2: flat L2 norm of every tensor in params.
    try:
        flat = []
        for v in params.values():
            flat.append(v.detach().reshape(-1).double())
        if flat:
            record["params_l2"] = float(torch.cat(flat).norm().item())
    except Exception as e:
        record["params_l2"] = None
        record.setdefault("warnings", []).append(f"params_l2: {type(e).__name__}: {e}")

    # Differentiability gate: backprop the photometric loss end-to-end. The
    # primary target is the moving image (exercises the implicit-diff VJP);
    # grad-carrying params are included so the report also covers the
    # transform parameters when they are differentiable.
    try:
        if warped.grad_fn is None and not warped.requires_grad:
            record["differentiable_reason"] = "warped_has_no_grad_history"
        else:
            targets: list[torch.Tensor] = []
            target_names: list[str] = []
            if moving_t.requires_grad:
                targets.append(moving_t)
                target_names.append("moving_image")
            for k, v in params.items():
                if isinstance(v, torch.Tensor) and v.requires_grad:
                    targets.append(v)
                    target_names.append(f"params[{k}]")
            if not targets:
                record["differentiable_reason"] = "no_grad_targets_available"
            else:
                t0 = time.perf_counter()
                loss = ((warped - fixed_t) ** 2).mean()
                grads = torch.autograd.grad(loss, targets, retain_graph=False,
                                            allow_unused=True)
                record["backward_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                ok = True
                bad = None
                for name, g in zip(target_names, grads):
                    if g is None or not torch.isfinite(g).all().item():
                        ok = False
                        bad = name
                        break
                record["differentiable_ok"] = ok
                record["differentiable_targets"] = target_names
                record["differentiable_reason"] = (
                    "ok" if ok else f"nan_or_unused_grad@{bad}"
                )
    except Exception as e:
        record["differentiable_reason"] = f"{type(e).__name__}: {e}"

    return record


# ---------------------------------------------------------------------------
# SimpleITK reference
# ---------------------------------------------------------------------------

def _run_simpleitk(moving_np: np.ndarray, fixed_np: np.ndarray,
                   transform_kind: str, metric: str,
                   save_warped_to: Path | None = None) -> dict[str, Any]:
    """Reference registration via SimpleITK.

    ``transform_kind`` in {"translation", "affine", "bspline"}.
    ``metric`` in {"mean_squares", "correlation"}.
    """
    record: dict[str, Any] = {
        "sitk_error": None,
        "oracle_rmse": None,
        "oracle_runtime_ms": None,
    }
    try:
        import SimpleITK as sitk  # noqa: WPS433 -- oracle is the one allowed importer
    except ImportError as e:
        record["sitk_error"] = f"SimpleITK not installed: {e}"
        return record

    try:
        fixed_im = sitk.GetImageFromArray(fixed_np.astype(np.float32))
        moving_im = sitk.GetImageFromArray(moving_np.astype(np.float32))
        for im in (fixed_im, moving_im):
            im.SetSpacing([1.0, 1.0])
            im.SetOrigin([0.0, 0.0])

        if transform_kind == "translation":
            init_tx = sitk.TranslationTransform(fixed_im.GetDimension())
        elif transform_kind == "affine":
            init_tx = sitk.CenteredTransformInitializer(
                fixed_im, moving_im,
                sitk.AffineTransform(fixed_im.GetDimension()),
                sitk.CenteredTransformInitializerFilter.GEOMETRY,
            )
        elif transform_kind == "bspline":
            mesh_size = [4 - 3] * fixed_im.GetDimension()  # 4x4 control grid => mesh 1x1
            init_tx = sitk.BSplineTransformInitializer(
                image1=fixed_im, transformDomainMeshSize=mesh_size, order=3,
            )
        else:
            raise ValueError(f"unsupported transform_kind: {transform_kind}")

        reg = sitk.ImageRegistrationMethod()
        if metric == "mean_squares":
            reg.SetMetricAsMeanSquares()
        elif metric == "correlation":
            reg.SetMetricAsCorrelation()
        elif metric == "mattes_mi":
            # Multi-modal (T1<->T2) metric: WM/CSF intensities invert between
            # modalities, so mean_squares/correlation are invalid and Mattes
            # Mutual Information is the canonical oracle (Mattes et al., TMI
            # 2003). bins=50 / sampling=20% are the standard hyperparameters
            # the domain-expert user will sanity-check (mission CLAUDE.md
            # "looks right": wrong Mattes bins/sampling% is a flagged trap).
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            # RANDOM 20% sampling with a PINNED seed -> deterministic oracle.
            # (sitkWallClock default would re-seed every run; see v3-C.)
            reg.SetMetricSamplingStrategy(sitk.ImageRegistrationMethod.RANDOM)
            reg.SetMetricSamplingPercentage(0.20, seed=SITK_SAMPLING_SEED)
        else:
            raise ValueError(f"unsupported metric: {metric}")

        reg.SetInterpolator(sitk.sitkLinear)
        if transform_kind == "bspline":
            reg.SetOptimizerAsLBFGSB(
                gradientConvergenceTolerance=1e-6,
                numberOfIterations=200,
                maximumNumberOfCorrections=5,
                maximumNumberOfFunctionEvaluations=1000,
                costFunctionConvergenceFactor=1e7,
            )
        else:
            reg.SetOptimizerAsRegularStepGradientDescent(
                learningRate=1.0, minStep=1e-6,
                numberOfIterations=300, gradientMagnitudeTolerance=1e-8,
            )
        reg.SetInitialTransform(init_tx, inPlace=False)
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

        t0 = time.perf_counter()
        final_tx = reg.Execute(fixed_im, moving_im)
        record["oracle_runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        warped_im = sitk.Resample(moving_im, fixed_im, final_tx,
                                  sitk.sitkLinear, 0.0, moving_im.GetPixelID())
        warped_np = sitk.GetArrayFromImage(warped_im)
        record["oracle_rmse"] = _rmse_image(warped_np, fixed_np)
        record["_warped_np"] = warped_np  # private, stripped before JSON emit
        if save_warped_to is not None:
            _save_png(warped_np, save_warped_to)
    except Exception as e:
        record["sitk_error"] = f"{type(e).__name__}: {e}"
    return record


# ---------------------------------------------------------------------------
# Pass criteria
# ---------------------------------------------------------------------------

def _check_pass(fixtures: list[dict[str, Any]],
                tolerance_abs: float, tolerance_rel: float) -> dict[str, Any]:
    our_vals = [f["our_rmse"] for f in fixtures if f.get("our_rmse") is not None]
    oracle_vals = [f["oracle_rmse"] for f in fixtures if f.get("oracle_rmse") is not None]
    diff_oks = [f.get("differentiable_ok", False) for f in fixtures]
    impl_missing = any(f.get("ours_error") == "implementation_missing" for f in fixtures)

    our_max = max(our_vals) if our_vals else None
    oracle_max = max(oracle_vals) if oracle_vals else None

    threshold = None
    pass_rmse: bool | None = None
    if our_max is not None and oracle_max is not None:
        threshold = (1.0 + tolerance_rel) * oracle_max + tolerance_abs
        pass_rmse = our_max <= threshold

    pass_diff = all(diff_oks) and len(diff_oks) == len(fixtures) and not impl_missing
    if impl_missing or any(f.get("our_rmse") is None for f in fixtures):
        pass_rmse = False if pass_rmse is None else pass_rmse
        pass_overall = False
    elif pass_rmse is None:
        pass_overall = False
    else:
        pass_overall = bool(pass_rmse and pass_diff)

    return {
        "our_rmse_max": our_max,
        "oracle_rmse_max": oracle_max,
        "rmse_threshold": threshold,
        "pass_rmse": pass_rmse,
        "pass_differentiable": pass_diff,
        "implementation_missing": impl_missing,
        "pass_overall": pass_overall,
        "tolerance_absolute": tolerance_abs,
        "tolerance_relative": tolerance_rel,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", required=True,
                    help="mission id, e.g. M-002 (selects the src/ to import from)")
    ap.add_argument("--data", default="data",
                    help="fixture data root containing MANIFEST.json (default: data)")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero on pass-criteria failure")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON to stdout (in addition to the report)")
    ap.add_argument("--tolerance-abs", type=float, default=1e-4)
    ap.add_argument("--tolerance-rel", type=float, default=0.10)
    ap.add_argument(
        "--save-images", default=None, metavar="DIR",
        help="If set, save per-fixture grayscale PNGs to DIR/<fixture>/"
             "{moving,fixed,our_warped,oracle_warped,diff_initial,diff_ours,diff_oracle}.png "
             "(consumed by frontend RegistrationBeforeAfter viz).",
    )
    ap.add_argument(
        "--force-model", default=None, choices=["affine", "bspline"],
        help="Override every fixture's model with this one (ablation: e.g. "
             "force-bspline on all fixtures to test that bspline subsumes affine).",
    )
    args = ap.parse_args()
    save_root = Path(args.save_images) if args.save_images else None

    data_root = Path(args.data)
    manifest_path = data_root / "MANIFEST.json"
    if not manifest_path.exists():
        print(f"FATAL: {manifest_path} not found.  Run `make data` first.",
              file=sys.stderr)
        return 3

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    fixture_entries = manifest.get("fixtures", [])
    if not fixture_entries:
        print("FATAL: MANIFEST.json has no fixtures.", file=sys.stderr)
        return 3

    register_fn = _import_our_register(args.mission)
    impl_ready = register_fn is not None

    fixture_records = []
    for entry in fixture_entries:
        name = entry["name"]
        fixed_np, moving_np, meta = _load_pair(data_root, entry)

        # Per-fixture sidecar dir, only when --save-images is set.
        fx_save_dir = (save_root / name) if save_root else None
        if fx_save_dir is not None:
            _save_png(moving_np, fx_save_dir / "moving.png")
            _save_png(fixed_np, fx_save_dir / "fixed.png")

        # SimpleITK side -- always runs so we know the baseline even when
        # our implementation isn't ready yet.  Force-model override applies
        # to BOTH sides so the ablation is apples-to-apples; bspline maps to
        # SITK BSplineTransform, affine to SITK AffineTransform.
        sitk_kind = meta.get("sitk_transform", "affine")
        if args.force_model == "bspline":
            sitk_kind = "bspline"
        elif args.force_model == "affine":
            sitk_kind = "affine"
        sitk_rec = _run_simpleitk(
            moving_np, fixed_np,
            transform_kind=sitk_kind,
            metric=meta.get("sitk_metric", "mean_squares"),
            save_warped_to=(fx_save_dir / "oracle_warped.png") if fx_save_dir else None,
        )

        # Our side -- gracefully handle missing implementation. Keep our
        # similarity metric aligned with the one SimpleITK is configured for on
        # this fixture: correlation -> NCC, else SSD (fair, like-for-like).
        sitk_metric = meta.get("sitk_metric", "mean_squares")
        # Keep our metric apples-to-apples with SITK's. A fixture that declares
        # its own `similarity` is authoritative (M-004 T1<->T2 fixtures set
        # "mind_ssc"); otherwise map from the SITK metric. This preserves M-002
        # behaviour exactly (its fixtures carry no `similarity` key and use
        # mean_squares/correlation -> ssd/ncc as before).
        _metric_to_sim = {"correlation": "ncc", "mattes_mi": "mind_ssc"}
        our_similarity = meta.get("similarity") or _metric_to_sim.get(sitk_metric, "ssd")
        our_model = args.force_model or meta.get("model", "affine")
        if impl_ready:
            ours_rec = _run_ours(register_fn, moving_np, fixed_np,
                                 model=our_model,
                                 similarity=our_similarity,
                                 save_warped_to=(fx_save_dir / "our_warped.png") if fx_save_dir else None)
        else:
            ours_rec = {
                "ours_error": "implementation_missing",
                "our_rmse": None,
                "forward_ms": None,
                "backward_ms": None,
                "differentiable_ok": False,
                "differentiable_reason": "implementation_missing",
                "params_l2": None,
            }

        # Diff heatmaps -- shared vmax across the three so the colormap is
        # comparable; if any side has no warped image, skip that diff.
        if fx_save_dir is not None:
            our_warp = ours_rec.get("_warped_np")
            ora_warp = sitk_rec.get("_warped_np")
            candidates = [np.abs(moving_np - fixed_np)]
            if isinstance(our_warp, np.ndarray):
                candidates.append(np.abs(our_warp - fixed_np))
            if isinstance(ora_warp, np.ndarray):
                candidates.append(np.abs(ora_warp - fixed_np))
            shared_vmax = float(max(c.max() for c in candidates)) if candidates else 0.0
            _save_diff_png(moving_np, fixed_np, fx_save_dir / "diff_initial.png", vmax=shared_vmax)
            if isinstance(our_warp, np.ndarray):
                _save_diff_png(our_warp, fixed_np, fx_save_dir / "diff_ours.png", vmax=shared_vmax)
            if isinstance(ora_warp, np.ndarray):
                _save_diff_png(ora_warp, fixed_np, fx_save_dir / "diff_oracle.png", vmax=shared_vmax)

        # Strip private warped-array fields before merging into the record so
        # the JSON stays clean (numpy arrays aren't JSON-serializable anyway).
        ours_rec.pop("_warped_np", None)
        sitk_rec.pop("_warped_np", None)

        record = {
            "name": name,
            "model": our_model,
            "model_source": "forced" if args.force_model else "fixture_default",
            **ours_rec,
            **sitk_rec,
        }
        fixture_records.append(record)

    summary = _check_pass(
        fixture_records,
        tolerance_abs=args.tolerance_abs,
        tolerance_rel=args.tolerance_rel,
    )

    report = {
        "mission": args.mission,
        "data_root": str(data_root),
        "implementation_ready": impl_ready,
        "fixtures": fixture_records,
        "summary": summary,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        # Compact human-readable report.
        print(f"mission={args.mission}  implementation_ready={impl_ready}")
        for r in fixture_records:
            our = f"{r['our_rmse']:.6e}" if r['our_rmse'] is not None else "—"
            oracle = f"{r['oracle_rmse']:.6e}" if r['oracle_rmse'] is not None else "—"
            d = "✓" if r["differentiable_ok"] else "✗"
            print(f"  {r['name']:22s}  our={our}  oracle={oracle}  diff={d}")
        print(f"summary  pass={summary['pass_overall']}  "
              f"rmse_max(our/oracle/threshold)="
              f"{summary['our_rmse_max']}/{summary['oracle_rmse_max']}/{summary['rmse_threshold']}  "
              f"diff_all={summary['pass_differentiable']}")

    if not args.strict:
        return 0
    if not impl_ready:
        return 2
    return 0 if summary["pass_overall"] else 1


if __name__ == "__main__":
    sys.exit(main())
