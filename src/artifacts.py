"""
Snapshot helpers: restore saved outputs and load them without retraining.

The Colab notebook has a ``RERUN_TRAINING`` switch.  When it is ``False``
(default) the notebook restores the saved ``outputs/`` snapshot and calls the
``load_phase*_outputs`` helpers below, which rebuild the same result
dictionaries that the ``run_phase*`` functions return (tables, histories and
figures loaded from disk) without running any training.

All functions here are torch-free except ``load_phase3_outputs``'s optional
comparison rebuild, which only imports :mod:`src.phase3` lazily.
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

from . import config


# ---------------------------------------------------------------------------
# Snapshot restoration
# ---------------------------------------------------------------------------
def _dir_has_files(path: Path) -> bool:
    return path.is_dir() and any(p.is_file() for p in path.iterdir())


def restore_outputs_snapshot(
    zip_path,
    dest=".",
    required_dirs=("outputs/phase1", "outputs/phase2", "outputs/phase3"),
) -> bool:
    """
    Extract a saved ``outputs/`` snapshot zip when the local outputs are missing.

    Called by the notebook when ``RERUN_TRAINING = False``.  Existing local
    outputs are never overwritten; only missing ``outputs/<name>/`` folders
    found in the zip are extracted.  Returns ``True`` if anything was restored.
    """
    dest = Path(dest)
    required = tuple(str(r).replace("\\", "/") for r in required_dirs)
    missing = [r for r in required if not _dir_has_files(dest / r)]
    zp = Path(zip_path)
    if not zp.exists():
        if not missing:
            print("Saved outputs snapshot already present - using local outputs.")
            return False
        raise FileNotFoundError(
            "RERUN_TRAINING = False, but saved outputs are missing ("
            + ", ".join(missing)
            + f") and no snapshot zip was found at {zp}.  Upload phase_outputs.zip "
            "there (or edit SNAPSHOT_ZIP), or set RERUN_TRAINING = True to train."
        )

    with zipfile.ZipFile(zp) as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        top_dirs = sorted({
            "/".join(n.split("/")[:2])
            for n in names
            if n.startswith("outputs/") and len(n.split("/")) >= 3
        })
        # Extract any snapshot folder missing locally (also phase3_extended
        # when the zip contains it), never overwriting folders already present.
        to_extract = [d for d in top_dirs if not _dir_has_files(dest / d)]
        if not to_extract:
            still_missing = [r for r in required if not _dir_has_files(dest / r)]
            if still_missing:
                raise ValueError(
                    f"{zp} does not contain the missing outputs folders: "
                    + ", ".join(still_missing)
                )
            print("Saved outputs snapshot already present - using local outputs.")
            return False
        members = [
            n for n in zf.namelist()
            if any(n.replace("\\", "/") == d
                   or n.replace("\\", "/").startswith(d + "/")
                   for d in to_extract)
        ]
        for member in members:
            zf.extract(member, dest)

    still_missing = [r for r in required if not _dir_has_files(dest / r)]
    if still_missing:
        raise ValueError(
            f"{zp} did not provide the required outputs folders: "
            + ", ".join(still_missing)
        )
    print(f"Restored saved snapshot from {zp} -> {dest} ({', '.join(to_extract)})")
    return True


# ---------------------------------------------------------------------------
# Generic loaders
# ---------------------------------------------------------------------------
def _require_dir(out_dir, default_dir, phase_name) -> Path:
    out = Path(default_dir if out_dir is None else out_dir)
    if not _dir_has_files(out):
        raise FileNotFoundError(
            f"No saved {phase_name} outputs found in {out}.  Put the outputs "
            "snapshot there (or upload phase_outputs.zip) or set "
            "RERUN_TRAINING = True to train."
        )
    return out


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing snapshot file: {path}")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(_require_file(path).read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(_require_file(path))


def _load_image(path: Path) -> Image.Image:
    _require_file(path)
    with Image.open(path) as im:
        return im.copy()


def _load_images(out: Path, pattern: str) -> list[Image.Image]:
    paths = sorted(out.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Missing snapshot figures: {out / pattern}")
    return [_load_image(p) for p in paths]


def _load_split_csv(out: Path, prefix: str) -> dict:
    """Rebuild a split dict from the ``<prefix>_{train,val,test}.csv`` files."""
    frames = {s: _read_csv(out / f"{prefix}_{s}.csv")
              for s in ("train", "val", "test")}
    classes = sorted(pd.concat(frames.values())["class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    return {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        **{
            key: [class_to_idx[c] for c in frames[s]["class"]]
            for s in ("train", "val", "test")
            for key in (f"y_{s}",)
        },
        **{
            key: frames[s]["path"].astype(str).tolist()
            for s in ("train", "val", "test")
            for key in (f"X_{s}",)
        },
    }


def make_wrong_reference_figure(predictions, dataset_root=None, split=None,
                                max_samples=8, pairs_per_row=2, title=None):
    """
    Build a figure showing, for each misclassified sample, the true test image
    next to an example image of the *predicted* person.

    ``predictions`` is a DataFrame or a path to a ``test_predictions.csv`` with
    columns ``path, true_label, predicted_label, confidence``.  ``dataset_root``
    is the folder holding the class sub-folders and ``split`` (e.g. ``"test"``)
    the preferred sub-folder for the reference image (``None`` for the flat
    Celebrity Faces layout).  Works on saved snapshots without retraining.
    """
    from . import data, viz

    df = (predictions if isinstance(predictions, pd.DataFrame)
          else pd.read_csv(predictions))
    default_title = ("Misclassified samples - true person (left) vs "
                     "predicted person example (right)")
    if not len(df):
        return viz.plot_wrong_predictions_with_reference(
            [], title=title or default_title, pairs_per_row=pairs_per_row)

    wrong = df[df["true_label"].astype(str)
               != df["predicted_label"].astype(str)].copy()
    wrong = wrong[wrong["path"].astype(str).map(lambda p: Path(p).exists())]
    if "confidence" in wrong.columns:
        wrong = wrong.sort_values("confidence", ascending=False)
    wrong = wrong.head(int(max_samples))

    items = []
    for _, row in wrong.iterrows():
        pred_cls = str(row["predicted_label"])
        ref = data.class_reference_image(pred_cls, root=dataset_root, split=split)
        items.append({
            "path": str(row["path"]),
            "true": str(row["true_label"]),
            "pred": pred_cls,
            "confidence": float(row.get("confidence", 0.0)),
            "correct": False,
            "reference_path": ref,
            "reference_label": pred_cls,
        })
    return viz.plot_wrong_predictions_with_reference(
        items, title=title or default_title, pairs_per_row=pairs_per_row)


def _add_misclassified_reference(figures: dict, name: str, out: Path,
                                 predictions_path: Path, dataset_root,
                                 split, title: str | None = None) -> None:
    """Load ``misclassified_reference.png`` or rebuild it from the saved CSV."""
    img_path = out / "misclassified_reference.png"
    if img_path.exists():
        figures[name] = _load_image(img_path)
        return
    if not predictions_path.exists():
        return
    try:
        df = pd.read_csv(predictions_path)
        if "true_label" not in df.columns or "predicted_label" not in df.columns:
            return
        if not (df["true_label"].astype(str)
                != df["predicted_label"].astype(str)).any():
            return
        fig = make_wrong_reference_figure(
            df, dataset_root=dataset_root, split=split,
            max_samples=8, title=title)
        # Only keep the figure when at least one test image could be loaded.
        if fig.axes and len(fig.axes) > 1:
            figures[name] = fig
        else:
            fig.clear()
    except Exception:
        return


def phase2_policy_is_current(info: dict) -> bool:
    """True when a saved Phase 2 run used the current max-epoch/early-stop policy."""
    info = info or {}
    want = config.PHASE2_EARLY_STOPPING or {}
    es = info.get("early_stopping") or {}
    try:
        requested = int(info.get("epochs_requested", 0))
    except (TypeError, ValueError):
        requested = 0
    if requested < int(config.PHASE2_MAX_EPOCHS):
        return False
    for key in ("monitor", "min_delta", "patience"):
        if key in want and es.get(key) != want[key]:
            return False
    return True


# ---------------------------------------------------------------------------
# Phase loaders
# ---------------------------------------------------------------------------
def load_phase1_outputs(out_dir=None) -> dict:
    """Load saved Phase 1 tables, splits and figures without recomputing them."""
    out = _require_dir(out_dir, config.OUTPUT_DIR, "Phase 1")
    pf_counts = _read_csv(out / "01_public_figures_counts.csv").drop(
        columns=["Unnamed: 0"], errors="ignore")
    cf_counts = _read_csv(out / "02_celebrity_faces_counts.csv").drop(
        columns=["Unnamed: 0"], errors="ignore")
    pf_summary = pd.read_csv(
        _require_file(out / "03_public_figures_split_summary.csv"), index_col=0)
    cf_summary = pd.read_csv(
        _require_file(out / "04_celebrity_faces_split_summary.csv"), index_col=0)
    overall = _read_csv(out / "05_overall_summary.csv")

    figures = {
        "pf_counts": _load_image(out / "pf_counts.png"),
        "pf_samples": _load_images(out, "pf_samples*.png"),
        "cf_samples": _load_images(out, "cf_samples*.png"),
    }
    return {
        "pf_counts": pf_counts,
        "cf_counts": cf_counts,
        "pf_summary": pf_summary,
        "cf_summary": cf_summary,
        "overall": overall,
        "pf_split": _load_split_csv(out, "public_figures"),
        "cf_split": _load_split_csv(out, "celebrity_faces"),
        "figures": figures,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


def _phase2_policy_line(info: dict) -> str:
    es = info.get("early_stopping") or {}
    line = f"Training policy        : max {info.get('epochs_requested', '?')} epochs"
    if es:
        line += (f", early stopping on {es.get('monitor')} "
                 f"(min_delta={es.get('min_delta')}, patience={es.get('patience')})")
        if info.get("stopped_early"):
            line += f", stopped at epoch {info.get('stopped_epoch')}"
    return line


def load_phase2_outputs(out_dir=None) -> dict:
    """Load saved Phase 2 (baseline CNN) results without retraining."""
    out = _require_dir(out_dir, config.PHASE2_OUTPUT_DIR, "Phase 2")
    info = _read_json(out / "run_info.json")
    history = _read_csv(out / "training_history.csv")
    metrics = _read_csv(out / "metrics.csv")
    per_class = _read_csv(out / "per_class_metrics.csv")
    top_confusions = _read_csv(out / "top_confusions.csv")

    figures = {
        "training_curves": _load_image(out / "training_curves.png"),
        "confusion_matrix": _load_image(out / "confusion_matrix.png"),
        "roc_curves": _load_image(out / "roc_curves.png"),
        "sample_predictions": _load_image(out / "sample_predictions.png"),
    }
    misclassified = out / "misclassified.png"
    if misclassified.exists():
        figures["misclassified"] = _load_image(misclassified)
    _add_misclassified_reference(
        figures, "misclassified_reference", out, out / "test_predictions.csv",
        config.PUBLIC_FIGURES_DIR, "test",
        title="Phase 2 baseline - misclassified samples: true person (left) "
              "vs predicted person example (right)")

    summary_text = "\n".join([
        "Phase 2 - Baseline CNN summary (loaded from saved snapshot)",
        f"Model                  : {info.get('model', 'BaselineCNN')}",
        f"Trainable parameters   : {info.get('trainable_params', 0):,}",
        f"Epochs completed       : {info.get('epochs_completed')} "
        f"(requested {info.get('epochs_requested')})",
        f"Best epoch             : {info.get('best_epoch')} | "
        f"val loss {info.get('best_val_loss', float('nan')):.4f} | "
        f"val acc {info.get('best_val_acc', float('nan')) * 100:.2f}%",
        f"Test loss              : {info.get('test_loss', float('nan')):.4f}",
        f"Test accuracy          : {info.get('test_acc', float('nan')) * 100:.2f}%",
        _phase2_policy_line(info),
        f"Outputs                : {out}",
    ])
    return {
        "history": history,
        "metrics": metrics,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "figures": figures,
        "run_info": info,
        "summary_text": summary_text,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


def _build_saved_comparison(out: Path, info: dict, best_row: dict,
                            metrics: pd.DataFrame, run_label: str,
                            best_name: str) -> pd.DataFrame:
    """Rebuild the comparison table from saved outputs (fallback: saved CSV)."""
    try:
        from .phase3 import build_comparison, load_phase2_reference, load_phase3_reference

        phase2_ref = load_phase2_reference()
        if phase2_ref is None:
            raise FileNotFoundError("Phase 2 reference outputs not found")
        metrics_values = {
            str(k): float(v)
            for k, v in zip(metrics["Metric"], metrics["Value"])
        }
        row = dict(best_row)
        row.setdefault("trainable_params", info.get("trainable_params"))
        row.setdefault(
            "total_time_sec",
            info.get("best_experiment_train_time_sec", row.get("total_time_sec")),
        )
        return build_comparison(
            phase2_ref, row, metrics_values, best_name,
            phase3_ref=None, run_label=run_label,
        )
    except Exception:
        comparison_path = out / "comparison_with_phase2.csv"
        if comparison_path.exists():
            df = pd.read_csv(comparison_path)
            # Older snapshots had an extra screening row; keep only the
            # Phase 2 baseline and the final improved model.
            model_col = df["Model"].astype(str)
            keep = ~model_col.str.contains(
                "original run|screening|15-epoch", case=False, regex=True)
            return df[keep].reset_index(drop=True)
        return pd.DataFrame()


def load_phase3_outputs(out_dir=None) -> dict:
    """Load saved Phase 3 / Phase 3 extended results without retraining."""
    out = _require_dir(out_dir, config.PHASE3_OUTPUT_DIR, "Phase 3")
    info = _read_json(out / "run_info.json")
    summary = _read_csv(out / "experiments_summary.csv")
    history = _read_csv(out / "training_history.csv")
    metrics = _read_csv(out / "metrics.csv")
    per_class = _read_csv(out / "per_class_metrics.csv")
    top_confusions = _read_csv(out / "top_confusions.csv")

    figures = {
        "experiments_summary": _load_image(out / "experiments_summary.png"),
        "training_curves": _load_image(out / "training_curves.png"),
        "confusion_matrix": _load_image(out / "confusion_matrix.png"),
        "roc_curves": _load_image(out / "roc_curves.png"),
        "sample_predictions": _load_image(out / "sample_predictions.png"),
    }
    misclassified = out / "misclassified.png"
    if misclassified.exists():
        figures["misclassified"] = _load_image(misclassified)
    _add_misclassified_reference(
        figures, "misclassified_reference", out, out / "test_predictions.csv",
        config.PUBLIC_FIGURES_DIR, "test",
        title="Phase 3 best model - misclassified samples: true person (left) "
              "vs predicted person example (right)")

    run_label = str(info.get("run_label", "Phase 3"))
    if "extended" in run_label.lower():
        run_label = "Phase 3"
    best_name = info.get("best_experiment")
    if best_name is None and (out / "best_experiment.json").exists():
        best_name = json.loads(
            (out / "best_experiment.json").read_text(encoding="utf-8")
        ).get("best_experiment")

    # The final snapshot should contain all six experiments (E1-E6, including
    # E2_no_dropout).  Older snapshots only have the five extended runs; recover
    # E2 from another snapshot folder when possible.
    if "name" in summary.columns and "E2_no_dropout" not in set(
            summary["name"].astype(str)):
        for cand in (out, Path(config.PHASE3_EXTENDED_OUTPUT_DIR),
                     Path(config.PHASE3_OUTPUT_DIR)):
            e2_row = _e2_row_from_snapshot(cand)
            if e2_row:
                order = {n: i for i, n in enumerate(config.PHASE3_TUNING_NAMES)}
                summary = pd.concat([summary, pd.DataFrame([e2_row])],
                                    ignore_index=True)
                summary["_ord"] = summary["name"].astype(str).map(order).fillna(999)
                summary = summary.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
                break

    best_row = {}
    if best_name is not None and "name" in summary.columns:
        match = summary[summary["name"] == best_name]
        if len(match):
            best_row = match.iloc[0].to_dict()
    if not best_row:
        best_row = {
            "name": best_name,
            "best_epoch": info.get("best_epoch"),
            "best_val_acc": info.get("best_val_acc"),
            "best_val_loss": info.get("best_val_loss"),
            "test_loss": info.get("test_loss"),
            "test_acc": info.get("test_acc"),
        }

    comparison = _build_saved_comparison(
        out, info, best_row, metrics, run_label, str(best_name))
    summary_text = "\n".join([
        f"{run_label} - Improved CNN summary (loaded from saved snapshot)",
        f"Best experiment        : {info.get('best_experiment')}",
        f"Best config            : {json.dumps(info.get('best_config', {}))}",
        f"Trainable parameters   : {info.get('trainable_params', 0):,}",
        f"Experiments            : {len(summary)} "
        f"({', '.join(str(n).split('_')[0] for n in summary['name'])})",
        f"Best epoch             : {info.get('best_epoch')} | "
        f"val loss {info.get('best_val_loss', float('nan')):.4f} | "
        f"val acc {info.get('best_val_acc', float('nan')) * 100:.2f}%",
        f"Test loss              : {info.get('test_loss', float('nan')):.4f}",
        f"Test accuracy          : {info.get('test_acc', float('nan')) * 100:.2f}%",
        f"Outputs                : {out}",
    ])
    return {
        "summary": summary,
        "best_experiment": best_row,
        "best_config": info.get("best_config"),
        "history": history,
        "metrics": metrics,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "figures": figures,
        "comparison": comparison,
        "run_info": info,
        "summary_text": summary_text,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


# ---------------------------------------------------------------------------
# Phase 4 loader (torch-free)
# ---------------------------------------------------------------------------
def _p4_summary_value(df: pd.DataFrame, group: str, col: str,
                      digits: int = 3) -> str:
    if "group" not in df.columns or col not in df.columns:
        return "n/a"
    match = df[df["group"].astype(str) == group]
    if not len(match):
        return "n/a"
    value = float(match.iloc[0][col])
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def load_phase4_outputs(out_dir=None) -> dict:
    """Load saved Phase 4 interpretation results without recomputing them."""
    out = _require_dir(out_dir, config.PHASE4_OUTPUT_DIR, "Phase 4")
    info = _read_json(out / "run_info.json")
    filter_stats = _read_csv(out / "filter_stats.csv")
    feature_stats = _read_csv(out / "feature_map_stats.csv")
    selected = _read_csv(out / "selected_test_images.csv")
    gradcam_metrics = _read_csv(out / "gradcam_metrics.csv")
    gradcam_summary = _read_csv(out / "gradcam_summary.csv")
    occlusion_metrics = _read_csv(out / "occlusion_metrics.csv")
    occlusion_summary = _read_csv(out / "occlusion_summary.csv")
    attribution_summary = _read_csv(out / "attribution_summary.csv")

    figures = {}
    for path in sorted(out.glob("*.png")):
        figures[path.stem] = _load_image(path)
    if not figures:
        raise FileNotFoundError(f"Missing Phase 4 figures in {out}")

    src = info.get("source_model", {}) or {}
    counts = info.get("selected_counts", {}) or {}
    val_acc = src.get("best_val_acc")
    test_acc = src.get("test_acc")
    val_txt = f"{val_acc * 100:.2f}%" if val_acc is not None else "n/a"
    test_txt = f"{test_acc * 100:.2f}%" if test_acc is not None else "n/a"
    counts_line = (
        f"{counts.get('correct', '?')} correct + "
        f"{counts.get('misclassified', '?')} misclassified "
        f"(gradient/feature analysis); {counts.get('occlusion_correct', '?')} "
        f"correct + {counts.get('occlusion_misclassified', '?')} "
        "misclassified (occlusion)"
    )
    filter_keys = ", ".join(str(l.get("key")) for l in info.get("filter_layers", []))
    feature_mods = ", ".join(str(l.get("module")) for l in info.get("feature_layers", []))

    summary_text = "\n".join([
        "Phase 4 - Model interpretation summary (loaded from saved snapshot)",
        f"Source model           : {src.get('model_class', 'ImprovedCNN')} "
        f"(best experiment: {src.get('best_experiment')})",
        f"Checkpoint             : {src.get('checkpoint_path')} "
        f"(epoch {src.get('best_epoch')}, val acc {val_txt}, test acc {test_txt})",
        f"Trainable parameters   : {int(src.get('trainable_params', 0)):,}",
        f"Device                 : {src.get('device', info.get('device'))}",
        f"Interpretation images  : {counts_line}",
        f"Filter layers          : {filter_keys}",
        f"Feature layers         : {feature_mods}",
        f"Grad-CAM target layer  : {info.get('gradcam_layer')} "
        "(last conv + ReLU, 14x14x256)",
        "Grad-CAM central mass (central 60% box, chance = 0.36): "
        f"correct {_p4_summary_value(gradcam_summary, 'correct', 'cam_central_mass_60')} | "
        f"misclassified {_p4_summary_value(gradcam_summary, 'misclassified', 'cam_central_mass_60')} | "
        f"all {_p4_summary_value(gradcam_summary, 'all', 'cam_central_mass_60')}",
        "Occlusion central share (central 60% box, chance = 0.36): "
        f"correct {_p4_summary_value(occlusion_summary, 'correct', 'occlusion_central_pos_drop_share_60')} | "
        f"misclassified {_p4_summary_value(occlusion_summary, 'misclassified', 'occlusion_central_pos_drop_share_60')} | "
        f"all {_p4_summary_value(occlusion_summary, 'all', 'occlusion_central_pos_drop_share_60')}",
        "Grad-CAM / occlusion agreement: "
        f"top-25% mask IoU {_p4_summary_value(occlusion_summary, 'all', 'gradcam_occlusion_top25_iou')} | "
        f"Pearson r {_p4_summary_value(occlusion_summary, 'all', 'gradcam_occlusion_pearson')}",
        f"Occlusion sensitivity  : {info.get('occlusion_patch')}x"
        f"{info.get('occlusion_patch')} patch, stride {info.get('occlusion_stride')} "
        f"({info.get('occlusion_grid')}), baseline = 0 (grey)",
        f"Outputs                : {out}",
    ])

    return {
        "filter_stats": filter_stats,
        "feature_stats": feature_stats,
        "selected": selected,
        "gradcam_metrics": gradcam_metrics,
        "gradcam_summary": gradcam_summary,
        "occlusion_metrics": occlusion_metrics,
        "occlusion_summary": occlusion_summary,
        "attribution_summary": attribution_summary,
        "figures": figures,
        "run_info": info,
        "summary_text": summary_text,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


# ---------------------------------------------------------------------------
# Phase 5 loader (torch-free)
# ---------------------------------------------------------------------------
def load_phase5_outputs(out_dir=None) -> dict:
    """Load saved Phase 5 transfer-learning + face-detection results without retraining."""
    out = _require_dir(out_dir, config.PHASE5_OUTPUT_DIR, "Phase 5")
    info = _read_json(out / "run_info.json")
    face_detection = _read_csv(out / "face_detection.csv")
    face_detection_summary = _read_csv(out / "face_detection_summary.csv")
    comparison = _read_csv(out / "comparison_original_vs_processed.csv")

    orig_dir = _require_dir(out / "original", out / "original", "Phase 5 original")
    proc_dir = _require_dir(out / "processed", out / "processed", "Phase 5 processed")
    metrics_original = _read_csv(orig_dir / "metrics.csv")
    metrics_processed = _read_csv(proc_dir / "metrics.csv")
    per_class_original = _read_csv(orig_dir / "per_class_metrics.csv")
    per_class_processed = _read_csv(proc_dir / "per_class_metrics.csv")
    top_confusions_original = _read_csv(orig_dir / "top_confusions.csv")
    top_confusions_processed = _read_csv(proc_dir / "top_confusions.csv")
    predictions_original = _read_csv(orig_dir / "test_predictions.csv")
    predictions_processed = _read_csv(proc_dir / "test_predictions.csv")

    head_dir = out / "transfer_head"
    head_history = (_read_csv(head_dir / "training_history.csv")
                    if (head_dir / "training_history.csv").exists()
                    else pd.DataFrame())

    margin_dir = out / config.PHASE5_MARGIN_DIR
    margin_sweep = (_read_csv(margin_dir / "margin_sweep.csv")
                    if (margin_dir / "margin_sweep.csv").exists()
                    else pd.DataFrame())
    framing_stats = (_read_csv(margin_dir / "framing_stats.csv")
                     if (margin_dir / "framing_stats.csv").exists()
                     else pd.DataFrame())

    figures = {}
    for name, path in (
        ("face_detection_grid", out / "face_detection_grid.png"),
        ("comparison", out / "comparison.png"),
        ("training_curves", head_dir / "training_curves.png"),
        ("original_confusion_matrix", orig_dir / "confusion_matrix.png"),
        ("original_roc_curves", orig_dir / "roc_curves.png"),
        ("original_sample_predictions", orig_dir / "sample_predictions.png"),
        ("original_misclassified_reference", orig_dir / "misclassified_reference.png"),
        ("processed_confusion_matrix", proc_dir / "confusion_matrix.png"),
        ("processed_roc_curves", proc_dir / "roc_curves.png"),
        ("processed_sample_predictions", proc_dir / "sample_predictions.png"),
        ("processed_misclassified_reference", proc_dir / "misclassified_reference.png"),
        ("margin_sweep", margin_dir / "margin_sweep.png"),
        ("margin_examples", margin_dir / "margin_examples.png"),
    ):
        if path.exists():
            figures[name] = _load_image(path)
    _add_misclassified_reference(
        figures, "original_misclassified_reference", orig_dir,
        orig_dir / "test_predictions.csv", config.CELEBRITY_FACES_DIR, None,
        title="Celebrity Faces original - misclassified samples: true person "
              "(left) vs predicted person example (right)")
    _add_misclassified_reference(
        figures, "processed_misclassified_reference", proc_dir,
        proc_dir / "test_predictions.csv", config.PHASE5_FACE_DIR, None,
        title="Celebrity Faces MTCNN - misclassified samples: true person "
              "(left) vs predicted person example (right)")
    if not figures:
        raise FileNotFoundError(f"Missing Phase 5 figures in {out}")

    src = info.get("source_model", {}) or {}
    orig = info.get("original_test", {}) or {}
    proc = info.get("processed_test", {}) or {}
    det = info.get("face_detection", {}) or {}
    mtcnn = info.get("mtcnn", {}) or {}
    orig_acc = orig.get("accuracy")
    proc_acc = proc.get("accuracy")
    delta_pp = ((proc_acc - orig_acc) * 100
                if orig_acc is not None and proc_acc is not None else float("nan"))
    total_det = max(int(det.get("total", 0)), 1)
    det_rate = int(det.get("detected", 0)) / total_det

    summary_text = "\n".join([
        "Phase 5 - Transfer Learning & Face Detection summary (loaded from saved snapshot)",
        f"Source model           : {src.get('model_class', 'ImprovedCNN')} "
        f"({src.get('best_experiment')}, {int(src.get('trainable_params', 0)):,} trainable params)",
        f"Source checkpoint      : {src.get('checkpoint_path')}",
        f"Transfer approach      : frozen backbone + new {info.get('num_classes')}-class "
        "classifier (only the classifier is trained)",
        f"Trainable head params  : {int(info.get('head_trainable_params', 0)):,}",
        f"Frozen backbone params : {int(info.get('frozen_params', 0)):,}",
        f"Head training          : {info.get('optimizer')} lr {info.get('lr')}, "
        f"batch {info.get('batch_size')}, weight decay {info.get('weight_decay')}, "
        f"dropout {info.get('dropout')}",
        f"Data                   : {info.get('train_samples')} train / "
        f"{info.get('val_samples')} val / {info.get('test_samples')} test "
        f"(Celebrity Faces, split seed {info.get('seed')})",
        f"Best head epoch        : {info.get('best_epoch')} | "
        f"val loss {info.get('best_val_loss', float('nan')):.4f} | "
        f"val acc {info.get('best_val_acc', float('nan')) * 100:.2f}%",
        f"Face detection         : MTCNN thresholds {mtcnn.get('thresholds')}, "
        f"keep_all={mtcnn.get('keep_all')}, margin {mtcnn.get('margin')} | "
        f"{det.get('detected')}/{det.get('total')} faces ({det_rate * 100:.2f}%)",
        f"Original test          : loss {orig.get('loss', float('nan')):.4f} | "
        f"acc {(orig_acc or float('nan')) * 100:.2f}%",
        f"MTCNN-processed test   : loss {proc.get('loss', float('nan')):.4f} | "
        f"acc {(proc_acc or float('nan')) * 100:.2f}%",
        f"Delta (processed - original): acc {delta_pp:+.2f} pp | "
        f"loss {(proc.get('loss', 0.0) - orig.get('loss', 0.0)):+.4f}",
        f"Outputs                : {out}",
    ])

    return {
        "head_fit": {"history": head_history, "best_epoch": info.get("best_epoch"),
                     "best_val_acc": info.get("best_val_acc"),
                     "best_val_loss": info.get("best_val_loss")},
        "face_detection": face_detection,
        "face_detection_summary": face_detection_summary,
        "metrics_original": metrics_original,
        "metrics_processed": metrics_processed,
        "per_class_original": per_class_original,
        "per_class_processed": per_class_processed,
        "top_confusions_original": top_confusions_original,
        "top_confusions_processed": top_confusions_processed,
        "predictions_original": predictions_original,
        "predictions_processed": predictions_processed,
        "comparison": comparison,
        "margin_sweep": margin_sweep,
        "framing_stats": framing_stats,
        "figures": figures,
        "run_info": info,
        "summary_text": summary_text,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


# ---------------------------------------------------------------------------
# Bonus loader: partial fine-tuning (torch-free)
# ---------------------------------------------------------------------------
def load_finetune_outputs(out_dir=None) -> dict:
    """Load the saved partial fine-tuning (bonus) sweep results without retraining."""
    base = Path(config.PHASE5_OUTPUT_DIR if out_dir is None else out_dir)
    out = (base if base.name == config.PHASE5_FT_DIR
           else base / config.PHASE5_FT_DIR)
    out = _require_dir(out, out, "Bonus fine-tuning")
    info = _read_json(out / "run_info.json")
    comparison = _read_csv(out / "comparison.csv")

    figures = {"comparison": _load_image(out / "comparison.png")}

    per_variant = {}
    for name in [v["name"] for v in (info.get("variants", []) or [])]:
        v_dir = out / name
        orig_dir, proc_dir = v_dir / "original", v_dir / "processed"
        v_figures = {}
        for key, path in (
            ("training_curves", v_dir / "training_curves.png"),
            ("original_confusion_matrix", orig_dir / "confusion_matrix.png"),
            ("original_roc_curves", orig_dir / "roc_curves.png"),
            ("original_sample_predictions", orig_dir / "sample_predictions.png"),
            ("processed_confusion_matrix", proc_dir / "confusion_matrix.png"),
            ("processed_roc_curves", proc_dir / "roc_curves.png"),
            ("processed_sample_predictions", proc_dir / "sample_predictions.png"),
        ):
            if path.exists():
                v_figures[key] = _load_image(path)
        per_variant[name] = {
            "run_info": (_read_json(v_dir / "run_info.json")
                         if (v_dir / "run_info.json").exists() else {}),
            "history": (_read_csv(v_dir / "training_history.csv")
                        if (v_dir / "training_history.csv").exists()
                        else pd.DataFrame()),
            "metrics_original": (_read_csv(orig_dir / "metrics.csv")
                                 if (orig_dir / "metrics.csv").exists()
                                 else pd.DataFrame()),
            "metrics_processed": (_read_csv(proc_dir / "metrics.csv")
                                  if (proc_dir / "metrics.csv").exists()
                                  else pd.DataFrame()),
            "per_class_original": (_read_csv(orig_dir / "per_class_metrics.csv")
                                   if (orig_dir / "per_class_metrics.csv").exists()
                                   else pd.DataFrame()),
            "per_class_processed": (_read_csv(proc_dir / "per_class_metrics.csv")
                                    if (proc_dir / "per_class_metrics.csv").exists()
                                    else pd.DataFrame()),
            "top_confusions_original": (_read_csv(orig_dir / "top_confusions.csv")
                                        if (orig_dir / "top_confusions.csv").exists()
                                        else pd.DataFrame()),
            "top_confusions_processed": (_read_csv(proc_dir / "top_confusions.csv")
                                         if (proc_dir / "top_confusions.csv").exists()
                                         else pd.DataFrame()),
            "figures": v_figures,
            "summary_text": ((v_dir / "summary.txt").read_text(encoding="utf-8")
                             if (v_dir / "summary.txt").exists() else ""),
            "output_dir": str(v_dir),
        }
        figures.update({f"{name}_{k}": v for k, v in v_figures.items()})
    if not figures:
        raise FileNotFoundError(f"Missing bonus fine-tuning figures in {out}")

    lines = [
        "Bonus - partial fine-tuning summary (loaded from saved snapshot)",
        "Frozen reference       : Phase 5 head-only transfer "
        f"(original {(info.get('frozen_reference', {}).get('original_test_accuracy', float('nan')) or float('nan')) * 100:.2f}% | "
        f"MTCNN {(info.get('frozen_reference', {}).get('processed_test_accuracy', float('nan')) or float('nan')) * 100:.2f}%)",
        f"Fine-tuning recipe     : adam, lr backbone {info.get('lr_backbone')} / "
        f"head {info.get('lr_head')}, batch {info.get('batch_size')}, weight decay "
        f"{info.get('weight_decay')}, dropout {info.get('dropout')}, augment "
        f"{info.get('augment')}, max {info.get('epochs')} epochs",
        f"Variants               : {', '.join(per_variant) if per_variant else 'n/a'}",
        f"Outputs                : {out}",
    ]

    return {
        "variants": per_variant,
        "comparison": comparison,
        "figures": figures,
        "run_info": info,
        "summary_text": "\n".join(lines),
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


def _e2_row_from_snapshot(candidate: Path):
    """Try to recover the E2_no_dropout summary row from another snapshot."""
    # 1) experiment_info.json inside the experiment folder (richest source)
    info_path = candidate / "experiments" / "E2_no_dropout" / "experiment_info.json"
    if info_path.exists():
        try:
            return json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    # 2) experiments_summary.csv of another snapshot
    summary_path = candidate / "experiments_summary.csv"
    if summary_path.exists():
        try:
            df = pd.read_csv(summary_path)
            if "name" in df.columns:
                match = df[df["name"].astype(str) == "E2_no_dropout"]
                if len(match):
                    return match.iloc[0].to_dict()
        except Exception:
            pass
    # 3) older comparison_with_phase2.csv contains an E2 pilot row
    comp_path = candidate / "comparison_with_phase2.csv"
    if comp_path.exists():
        try:
            comp = pd.read_csv(comp_path)
            model_col = comp["Model"].astype(str)
            match = comp[model_col.str.contains("E2_no_dropout", regex=False)]
            if len(match):
                r = match.iloc[0]
                cfg = next((e for e in config.PHASE3_EXPERIMENTS
                            if e["name"] == "E2_no_dropout"), {})
                return {
                    "name": "E2_no_dropout",
                    "model": cfg.get("model", "improved"),
                    "optimizer": cfg.get("optimizer", "adam"),
                    "lr": cfg.get("lr", 1e-3),
                    "batch_size": cfg.get("batch_size", 32),
                    "weight_decay": cfg.get("weight_decay", 1e-4),
                    "dropout": cfg.get("dropout", 0.0),
                    "augment": cfg.get("augment", True),
                    "methods": "BatchNorm, Augmentation (flip/rot/jitter), Weight decay(0.0001)",
                    "trainable_params": r.get("Trainable params"),
                    "epochs_completed": 15,
                    "epochs_target": int(config.PHASE3_MAX_EPOCHS),
                    "stopped_early": False,
                    "best_epoch": r.get("Best epoch"),
                    "best_val_acc": r.get("Best val accuracy"),
                    "best_val_loss": r.get("Best val loss"),
                    "test_loss": r.get("Test loss"),
                    "test_acc": r.get("Test accuracy"),
                    "total_time_sec": r.get("Training time (s)"),
                }
        except Exception:
            pass
    # 4) partial experiment folder from the 15-epoch pilot (val metrics only)
    hist_path = candidate / "experiments" / "E2_no_dropout" / "training_history.csv"
    if hist_path.exists():
        try:
            h = pd.read_csv(hist_path)
            if len(h):
                best = h.sort_values(["val_acc", "val_loss"],
                                     ascending=[False, True]).iloc[0]
                last = h.iloc[-1]
                cfg = next((e for e in config.PHASE3_EXPERIMENTS
                            if e["name"] == "E2_no_dropout"), {})
                return {
                    "name": "E2_no_dropout",
                    "model": cfg.get("model", "improved"),
                    "optimizer": cfg.get("optimizer", "adam"),
                    "lr": cfg.get("lr", 1e-3),
                    "batch_size": cfg.get("batch_size", 32),
                    "weight_decay": cfg.get("weight_decay", 1e-4),
                    "dropout": cfg.get("dropout", 0.0),
                    "augment": cfg.get("augment", True),
                    "methods": "BatchNorm, Augmentation (flip/rot/jitter), Weight decay(0.0001)",
                    "trainable_params": 596434,
                    "epochs_completed": int(h["epoch"].max()),
                    "epochs_target": int(config.PHASE3_MAX_EPOCHS),
                    "stopped_early": False,
                    "best_epoch": int(best["epoch"]),
                    "best_val_acc": float(best["val_acc"]),
                    "best_val_loss": float(best["val_loss"]),
                    "train_acc_at_best": float(best["train_acc"]),
                    "train_loss_at_best": float(best["train_loss"]),
                    "final_train_acc": float(last["train_acc"]),
                    "final_train_loss": float(last["train_loss"]),
                    "final_val_acc": float(last["val_acc"]),
                    "final_val_loss": float(last["val_loss"]),
                    "train_val_gap": float(last["train_acc"] - last["val_acc"]),
                    "total_time_sec": float(h["epoch_time_sec"].sum()),
                }
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Bonus loader: "Celebrity Twin" demo artifacts (torch-free)
# ---------------------------------------------------------------------------
def load_celebrity_twin_outputs(out_dir=None) -> dict:
    """Load the saved "Celebrity Twin" demo results without running the model."""
    base = Path(config.PHASE5_OUTPUT_DIR if out_dir is None else out_dir)
    out = (base if base.name == config.PHASE5_TWIN_DIR
           else base / config.PHASE5_TWIN_DIR)
    out = _require_dir(out, out, 'bonus "Celebrity Twin"')
    info = _read_json(out / "run_info.json")
    predictions = _read_csv(out / "twins_predictions.csv")
    consistency = (_read_csv(out / "twins_consistency.csv")
                   if (out / "twins_consistency.csv").exists() else None)

    figures = {}
    for name, path in (
        ("twins_pipeline", out / "twins_pipeline.png"),
        ("twins_rankings", out / "twins_rankings.png"),
        ("certificates", out / "certificates.png"),
    ):
        if path.exists():
            figures[name] = _load_image(path)
    if not figures:
        raise FileNotFoundError(f'Missing "Celebrity Twin" figures in {out}')

    overall = info.get("consistency", {}) or {}
    model = info.get("model", {}) or {}
    summary_text = "\n".join([
        'Bonus "Celebrity Twin" - summary (loaded from saved snapshot)',
        f"Model                  : {model.get('num_classes')}-class Phase 5 "
        "transfer model (head trained on the frozen Phase 3 backbone)",
        f"Checkpoint             : {model.get('checkpoint_path')}",
        f"Pipeline               : MTCNN main face -> margin "
        f"{(info.get('mtcnn', {}) or {}).get('margin')} crop -> 224x224 -> "
        f"softmax over {model.get('num_classes')} classes",
        f"Demo photos            : {len(predictions)}",
        (f"Top-1 twin correct     : {int(overall.get('Top-1 correct', 0))}/"
         f"{int(overall.get('Images', 0))} test images "
         f"({float(overall.get('Top-1 rate', float('nan'))) * 100:.2f}%, "
         "chance 9.09%)"
         if overall else "Top-1 twin correct     : not evaluated"),
        f"Outputs                : {out}",
    ])

    return {
        "predictions": predictions,
        "consistency": consistency,
        "figures": figures,
        "run_info": info,
        "summary_text": summary_text,
        "output_dir": str(out),
        "loaded_from_snapshot": True,
    }


def find_phase3_output_dir(preferred=None) -> Path:
    """Locate a saved final Phase 3 snapshot (Drive or local fallback).

    A valid final snapshot contains the six tuning experiments (E1-E6,
    including E2_no_dropout); snapshots that only have the five extended runs
    are accepted, in which case :func:`load_phase3_outputs` merges the E2 row
    from another snapshot when it can find it.
    """
    candidates = []
    for value in (preferred, config.PHASE3_EXTENDED_OUTPUT_DIR,
                  config.PHASE3_OUTPUT_DIR):
        if value is None:
            continue
        path = Path(value)
        if path not in candidates:
            candidates.append(path)
    expected_names = set(config.PHASE3_TUNING_NAMES)
    core_names = expected_names - {"E2_no_dropout"}
    for path in candidates:
        info_path = path / "run_info.json"
        summary_path = path / "experiments_summary.csv"
        if not (info_path.exists()
                and summary_path.exists()
                and (path / "metrics.csv").exists()):
            continue
        try:
            summary = pd.read_csv(summary_path)
        except Exception:
            continue
        names = set(summary.get("name", pd.Series(dtype=str)).astype(str))
        if (core_names.issubset(names)
                and names.issubset(expected_names)
                and len(summary) in (len(core_names), len(expected_names))):
            return path
    raise FileNotFoundError(
        "No saved Phase 3 snapshot found.  Looked in: "
        + ", ".join(str(p) for p in candidates)
        + ".  Put the final Phase 3 outputs there (e.g. on Google Drive under "
        "MyDrive/Colab Notebooks/CI_CNN/outputs/phase3_extended), restore a "
        "phase_outputs.zip that contains them, or set RERUN_TRAINING = True to train."
    )


# Backwards-compatible alias for earlier versions.
find_extended_output_dir = find_phase3_output_dir
