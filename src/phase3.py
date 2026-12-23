"""
Phase 3 — Model improvement, hyperparameter tuning & overfitting control.

What this phase does (matching the assignment):

* Starts from the Phase 2 baseline analysis and applies several changes to
  control overfitting and improve validation/test performance:
  - **BatchNorm2d** after every convolution and **Dropout** (Dropout2d after
    each block + Dropout before the classifier) in ``ImprovedCNN``;
  - **data augmentation** for training only (horizontal flip, ±8° rotation,
    mild colour jitter) -- validation/test transforms stay unchanged;
  - **weight decay** in the optimizer.
* Runs a **hyperparameter-tuning grid** (defined in ``config.PHASE3_EXPERIMENTS``)
  in which optimizer, learning rate, batch size, dropout rate, weight decay and
  augmentation are varied one factor at a time around a reference improved
  configuration.  Every experiment is trained on the Public Figures train split
  and evaluated on the validation split after every epoch; results are collected
  in ``experiments_summary.csv`` and the best validation accuracy wins (ties
  broken by lower validation loss).
* Evaluates the **best experiment's best checkpoint** on the untouched test set
  with the same metrics as Phase 2 (Accuracy, Precision, Recall, F1, AUC,
  confusion matrix, ROC curves, sample predictions) and produces a direct
  comparison table against the Phase 2 baseline when its outputs are available.

All training/evaluation/plotting logic is reused from :mod:`src.engine`,
:mod:`src.model`, :mod:`src.data` and :mod:`src.viz`.

Outputs are written to ``outputs/phase3/``::

    experiments/<name>/best_model.pt          best checkpoint of each experiment
    experiments/<name>/last_checkpoint.pt     latest epoch (resume support)
    experiments/<name>/training_history.csv   per-epoch metrics of each experiment
    experiments/<name>/training_curves.png    curves of each experiment
    experiments_summary.csv                   one row per tuning experiment
    experiments_summary.png                   bar chart of best validation accuracy
    best_experiment.json                      name + configuration of the winner
    best_model.pt                             copy of the winning experiment checkpoint
    architecture.txt                          final model layers + parameter count
    training_history.csv / training_curves.png  winning experiment's history/curves
    metrics.csv, per_class_metrics.csv, top_confusions.csv,
    confusion_matrix.csv (+ *_normalized.csv), confusion_matrix.png,
    roc_curves.png, sample_predictions.png, misclassified.png,
    test_predictions.csv                      test evaluation artifacts
    comparison_with_phase2.csv                baseline vs improved summary
    run_info.json                             all settings, timings and summary

Run as a script::

    python -m src.phase3
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from . import config, data, viz
from .model import build_model, count_parameters, model_summary_text
from .engine import evaluate_model_on_test, fit_model, get_device, make_optimizer, set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def describe_methods(exp: dict) -> str:
    """Human-readable list of the regularisation / augmentation methods used."""
    parts = []
    model_type = str(exp.get("model", "improved")).lower()
    if model_type == "improved":
        parts.append("BatchNorm")
    dropout = float(exp.get("dropout", 0.0))
    if dropout > 0.0:
        parts.append(f"Dropout(p={dropout:g})")
    if bool(exp.get("augment", False)):
        parts.append("Augmentation (flip/rot/jitter)")
    weight_decay = float(exp.get("weight_decay", 0.0))
    if weight_decay > 0.0:
        parts.append(f"Weight decay({weight_decay:g})")
    return ", ".join(parts) if parts else "None"


def _to_builtin(value):
    """Convert NumPy scalars to plain Python types (for JSON serialisation)."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _summary_row(exp: dict, exp_name: str, fit: dict, history: pd.DataFrame,
                 n_params: int, exp_dir) -> dict:
    """Build one row of the experiments-summary table."""
    has_history = len(history) > 0
    last = history.iloc[-1] if has_history else None
    best_epoch = int(fit["best_epoch"])
    best_rows = history.loc[history["epoch"] == best_epoch] if has_history else history
    best_row = best_rows.iloc[0] if len(best_rows) else last

    return {
        "name": exp_name,
        "model": str(exp.get("model", "improved")).lower(),
        "optimizer": str(exp.get("optimizer", "adam")).lower(),
        "lr": float(exp.get("lr", config.PHASE2_LR)),
        "batch_size": int(exp.get("batch_size", config.PHASE2_BATCH_SIZE)),
        "weight_decay": float(exp.get("weight_decay", 0.0)),
        "dropout": float(exp.get("dropout", 0.0)),
        "augment": bool(exp.get("augment", False)),
        "methods": describe_methods(exp),
        "trainable_params": int(n_params),
        "epochs_completed": int(fit["epochs_completed"]),
        "best_epoch": best_epoch,
        "best_val_acc": float(fit["best_val_acc"]),
        "best_val_loss": float(fit["best_val_loss"]),
        "train_acc_at_best": float(best_row["train_acc"]) if best_row is not None else float("nan"),
        "train_loss_at_best": float(best_row["train_loss"]) if best_row is not None else float("nan"),
        "final_train_acc": float(last["train_acc"]) if last is not None else float("nan"),
        "final_train_loss": float(last["train_loss"]) if last is not None else float("nan"),
        "final_val_acc": float(last["val_acc"]) if last is not None else float("nan"),
        "final_val_loss": float(last["val_loss"]) if last is not None else float("nan"),
        "train_val_gap": (float(last["train_acc"]) - float(last["val_acc"])) if last is not None else float("nan"),
        "total_time_sec": float(history["epoch_time_sec"].sum()) if has_history else 0.0,
        "experiment_dir": str(exp_dir) if exp_dir is not None else "",
    }


def run_experiment(exp: dict, split: dict, device, epochs: int, *,
                   seed: int = config.SEED, num_workers: int = 0,
                   save_dir=None, resume: bool = True,
                   log=print) -> dict:
    """Train and validate one Phase 3 experiment (optionally resumable)."""
    exp = dict(exp)
    exp_name = str(exp["name"])
    model_type = str(exp.get("model", "improved")).lower()
    dropout = float(exp.get("dropout", 0.0))
    batch_size = int(exp.get("batch_size", config.PHASE2_BATCH_SIZE))
    optimizer_name = str(exp.get("optimizer", "adam")).lower()
    lr = float(exp.get("lr", config.PHASE2_LR))
    weight_decay = float(exp.get("weight_decay", 0.0))
    augment = bool(exp.get("augment", False))
    momentum = float(exp.get("momentum", config.PHASE3_SGD_MOMENTUM))
    num_classes = len(split["classes"])

    set_seed(seed)
    train_loader, val_loader, _ = data.build_loaders(
        split, batch_size=batch_size, num_workers=num_workers, augment=augment)

    model = build_model(model_type, num_classes=num_classes, dropout=dropout)
    n_params = count_parameters(model, trainable_only=True)
    if n_params >= config.PHASE3_MAX_PARAMS:
        raise ValueError(
            f"Experiment {exp_name!r} model has {n_params:,} trainable parameters, "
            f"exceeding the Phase 3 limit of {config.PHASE3_MAX_PARAMS:,}.")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, optimizer_name, lr, weight_decay,
                               momentum=momentum)

    run_meta = {
        "name": exp_name,
        "model": model_type,
        "optimizer": optimizer_name,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "augment": augment,
        "momentum": momentum,
        "seed": int(seed),
        "img_size": int(config.IMG_SIZE),
        "num_classes": int(num_classes),
        "trainable_params": int(n_params),
    }
    resume_keys = ("model", "optimizer", "lr", "batch_size", "weight_decay",
                   "dropout", "augment", "momentum", "seed", "img_size",
                   "num_classes")

    save_dir = Path(save_dir) if save_dir is not None else None
    fit = fit_model(
        model, train_loader, val_loader, criterion, optimizer, device, epochs,
        run_meta=run_meta, resume_keys=resume_keys, resume=resume,
        save_dir=save_dir, log=log)
    history = fit["history"]
    summary = _summary_row(exp, exp_name, fit, history, n_params, save_dir)

    if save_dir is not None:
        (save_dir / "architecture.txt").write_text(
            model_summary_text(model), encoding="utf-8")
        curves_fig = viz.plot_training_curves(
            history, title=f"{exp_name} - training curves")
        curves_fig.savefig(save_dir / "training_curves.png", dpi=150,
                           bbox_inches="tight")
        plt.close(curves_fig)

    return {
        "summary": summary,
        "history": history,
        "model": model,
        "fit": fit,
        "config": exp,
        "save_dir": str(save_dir) if save_dir is not None else None,
    }


def load_phase2_reference():
    """Load the Phase 2 baseline metrics/timings if they exist on disk."""
    out = Path(config.PHASE2_OUTPUT_DIR)
    info_path = out / "run_info.json"
    metrics_path = out / "metrics.csv"
    if not (info_path.exists() and metrics_path.exists()):
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        mdf = pd.read_csv(metrics_path)
        vals = {str(k): float(v) for k, v in zip(mdf["Metric"], mdf["Value"])}
    except Exception:
        return None
    return {"info": info, "metrics": vals}


def build_comparison(phase2_ref, phase3_row: dict, phase3_metrics: dict,
                     best_name: str) -> pd.DataFrame:
    """Comparison table: Phase 2 baseline vs Phase 3 improved model."""
    rows = []
    if phase2_ref is not None:
        info = phase2_ref["info"]
        m = phase2_ref["metrics"]
        rows.append({
            "Model": "BaselineCNN (Phase 2)",
            "Best epoch": info.get("best_epoch"),
            "Best val accuracy": info.get("best_val_acc"),
            "Best val loss": info.get("best_val_loss"),
            "Test loss": info.get("test_loss"),
            "Test accuracy": info.get("test_acc"),
            "Precision (macro)": m.get("Precision (macro)"),
            "Recall (macro)": m.get("Recall (macro)"),
            "F1-score (macro)": m.get("F1-score (macro)"),
            "AUC (macro, one-vs-rest)": m.get("AUC (macro, one-vs-rest)"),
            "AUC (micro, one-vs-rest)": m.get("AUC (micro, one-vs-rest)"),
            "Top-5 accuracy": m.get("Top-5 accuracy"),
            "Trainable params": info.get("trainable_params"),
            "Training time (s)": info.get("total_training_time_sec"),
        })
    rows.append({
        "Model": f"ImprovedCNN (Phase 3, best: {best_name})",
        "Best epoch": phase3_row.get("best_epoch"),
        "Best val accuracy": phase3_row.get("best_val_acc"),
        "Best val loss": phase3_row.get("best_val_loss"),
        "Test loss": phase3_row.get("test_loss"),
        "Test accuracy": phase3_row.get("test_acc"),
        "Precision (macro)": phase3_metrics.get("Precision (macro)"),
        "Recall (macro)": phase3_metrics.get("Recall (macro)"),
        "F1-score (macro)": phase3_metrics.get("F1-score (macro)"),
        "AUC (macro, one-vs-rest)": phase3_metrics.get("AUC (macro, one-vs-rest)"),
        "AUC (micro, one-vs-rest)": phase3_metrics.get("AUC (micro, one-vs-rest)"),
        "Top-5 accuracy": phase3_metrics.get("Top-5 accuracy"),
        "Trainable params": phase3_row.get("trainable_params"),
        "Training time (s)": phase3_row.get("total_time_sec"),
    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 3 pipeline
# ---------------------------------------------------------------------------
def run_phase3(epochs=None, experiments=None, device=None, resume=True,
               save_outputs=True, seed=None, num_workers=None):
    """
    Run the Phase 3 hyperparameter-tuning grid and evaluate the best improved
    CNN on the Public Figures test set.

    Parameters default to :mod:`src.config` (``PHASE3_EPOCHS``,
    ``PHASE3_EXPERIMENTS``).  Each experiment has its own checkpoint under
    ``outputs/phase3/experiments/<name>/`` and is resumed automatically when
    ``resume=True`` and the configuration matches; pass ``resume=False`` to
    retrain every experiment from scratch.

    Returns a dict with ``model`` (best experiment's best checkpoint),
    ``summary`` (experiments DataFrame), ``best_experiment``, ``best_config``,
    ``history`` (best experiment history), the test evaluation outputs
    (``metrics``, ``per_class``, ``top_confusions``, ``figures`` ...),
    ``comparison`` (vs Phase 2 when available), ``run_info`` and
    ``summary_text``.
    """
    epochs = config.PHASE3_EPOCHS if epochs is None else int(epochs)
    experiments = [dict(e) for e in (
        config.PHASE3_EXPERIMENTS if experiments is None else experiments)]
    if not experiments:
        raise ValueError("No Phase 3 experiments were provided.")
    names = [str(e["name"]) for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must be unique.")
    seed = config.SEED if seed is None else int(seed)
    num_workers = config.NUM_WORKERS if num_workers is None else int(num_workers)

    if not Path(config.PUBLIC_FIGURES_DIR).is_dir():
        raise FileNotFoundError(
            f"Public Figures dataset not found at {config.PUBLIC_FIGURES_DIR!r}. "
            "Run the dataset cell of notebooks/project_colab.ipynb first.")

    dev = get_device(device)
    out_dir = Path(config.PHASE3_OUTPUT_DIR)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "experiments").mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    split = data.split_public_figures(seed=seed)
    class_names = list(split["classes"])
    n_classes = len(class_names)

    # ---- 1) hyperparameter-tuning experiments ----------------------------
    rows = []
    exp_results = {}
    for i, exp in enumerate(experiments, start=1):
        exp_name = str(exp["name"])
        exp_dir = (out_dir / "experiments" / exp_name) if save_outputs else None
        print(f"\n=== Phase 3 experiment {i}/{len(experiments)}: {exp_name} ===")
        res = run_experiment(
            exp, split, dev, epochs, seed=seed, num_workers=num_workers,
            save_dir=exp_dir, resume=resume)
        rows.append(res["summary"])
        exp_results[exp_name] = res
        print(f"-> {exp_name}: best val acc "
              f"{res['summary']['best_val_acc'] * 100:.2f}% "
              f"(epoch {res['summary']['best_epoch']}), "
              f"best val loss {res['summary']['best_val_loss']:.4f}")

    summary_df = pd.DataFrame(rows)
    best_idx = int(np.lexsort((
        summary_df["best_val_loss"].to_numpy(dtype=float),
        -summary_df["best_val_acc"].to_numpy(dtype=float)))[0])
    best_row = dict(rows[best_idx])
    best_name = str(best_row["name"])
    best_cfg = next(e for e in experiments if str(e["name"]) == best_name)
    best_res = exp_results[best_name]
    best_history = best_res["history"]

    # ---- 2) load the best experiment's best checkpoint -------------------
    best_model_type = str(best_cfg.get("model", "improved")).lower()
    best_dropout = float(best_cfg.get("dropout", 0.0))
    model = build_model(best_model_type, num_classes=n_classes, dropout=best_dropout)
    n_params = count_parameters(model, trainable_only=True)
    model.to(dev)
    if save_outputs:
        ckpt_path = out_dir / "experiments" / best_name / "best_model.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(best_res["model"].state_dict())
    else:
        model.load_state_dict(best_res["model"].state_dict())

    # ---- 3) test evaluation of the best improved model -------------------
    best_batch_size = int(best_cfg.get("batch_size", config.PHASE2_BATCH_SIZE))
    _, _, test_loader = data.build_loaders(
        split, batch_size=best_batch_size, num_workers=num_workers, augment=False)
    criterion = nn.CrossEntropyLoss()
    eval_out, test_figures = evaluate_model_on_test(
        model, test_loader, criterion, dev, class_names,
        paths=split["X_test"], seed=seed,
        title_prefix="Improved CNN", test_title="Public Figures test",
        out_dir=out_dir if save_outputs else None)
    test_loss = eval_out["test_loss"]
    test_acc = eval_out["test_acc"]

    # ---- 4) figures, comparison, run info --------------------------------
    experiments_fig = viz.plot_experiments_summary(
        summary_df,
        title="Phase 3 - hyperparameter tuning (best validation accuracy)")
    training_curves_fig = viz.plot_training_curves(
        best_history,
        title=f"Improved CNN ({best_name}) - training curves (Public Figures)")
    figures = {
        "experiments_summary": experiments_fig,
        "training_curves": training_curves_fig,
        **test_figures,
    }

    metrics_values = {str(k): float(v) for k, v in zip(
        eval_out["metrics"]["Metric"], eval_out["metrics"]["Value"])}
    best_row_with_test = dict(best_row)
    best_row_with_test["test_loss"] = float(test_loss)
    best_row_with_test["test_acc"] = float(test_acc)
    phase2_ref = load_phase2_reference()
    comparison = build_comparison(
        phase2_ref, best_row_with_test, metrics_values, best_name)

    best_train_time = float(best_history["epoch_time_sec"].sum()) if len(best_history) else 0.0
    total_tuning_time = float(sum(
        res["summary"]["total_time_sec"] for res in exp_results.values()))
    best_config_json = {str(k): _to_builtin(v) for k, v in best_cfg.items()}

    run_info = {
        "model": "ImprovedCNN" if best_model_type == "improved" else type(model).__name__,
        "model_type": best_model_type,
        "best_experiment": best_name,
        "best_config": best_config_json,
        "trainable_params": int(n_params),
        "epochs_requested": int(epochs),
        "best_epoch": int(best_row["best_epoch"]),
        "best_val_acc": float(best_row["best_val_acc"]),
        "best_val_loss": float(best_row["best_val_loss"]),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "train_samples": int(len(split["X_train"])),
        "val_samples": int(len(split["X_val"])),
        "test_samples": int(len(split["X_test"])),
        "best_experiment_train_time_sec": round(best_train_time, 2),
        "total_tuning_time_sec": round(total_tuning_time, 2),
        "num_experiments": int(len(experiments)),
        "seed": int(seed),
        "device": str(dev),
        "output_dir": str(out_dir),
        "experiments": [
            {k: _to_builtin(v) for k, v in row.items()} for row in rows],
    }

    summary_text = "\n".join([
        "Phase 3 - Improved CNN summary",
        f"Best experiment        : {best_name}",
        f"Model                  : {type(model).__name__} (from scratch, no pretrained weights)",
        f"Trainable parameters   : {n_params:,}  (limit: {config.PHASE3_MAX_PARAMS:,})",
        f"Methods                : {best_row['methods']}",
        f"Optimizer / lr         : {best_row['optimizer']} / {best_row['lr']:g} | "
        f"batch {best_row['batch_size']} | weight decay {best_row['weight_decay']:g}",
        f"Device                 : {dev}",
        f"Data                   : Public Figures | {len(split['X_train'])} train / "
        f"{len(split['X_val'])} val / {len(split['X_test'])} test",
        f"Experiments run        : {len(experiments)} x {epochs} epochs "
        f"(total tuning time {total_tuning_time:.1f} s)",
        f"Best epoch             : {best_row['best_epoch']} | "
        f"val loss {best_row['best_val_loss']:.4f} | "
        f"val acc {best_row['best_val_acc'] * 100:.2f}%",
        f"Test loss              : {test_loss:.4f}",
        f"Test accuracy          : {test_acc * 100:.2f}%",
    ])

    # ---- 5) save summary / final artifacts --------------------------------
    if save_outputs:
        summary_df.to_csv(out_dir / "experiments_summary.csv", index=False)
        (out_dir / "best_experiment.json").write_text(
            json.dumps({
                "best_experiment": best_name,
                "best_config": best_config_json,
                "best_epoch": int(best_row["best_epoch"]),
                "best_val_acc": float(best_row["best_val_acc"]),
                "best_val_loss": float(best_row["best_val_loss"]),
            }, indent=2), encoding="utf-8")
        experiments_fig.savefig(
            out_dir / "experiments_summary.png", dpi=150, bbox_inches="tight")
        training_curves_fig.savefig(
            out_dir / "training_curves.png", dpi=150, bbox_inches="tight")
        best_history.to_csv(out_dir / "training_history.csv", index=False)
        (out_dir / "architecture.txt").write_text(
            model_summary_text(model), encoding="utf-8")
        best_src = out_dir / "experiments" / best_name / "best_model.pt"
        if best_src.exists():
            shutil.copyfile(best_src, out_dir / "best_model.pt")
        comparison.to_csv(out_dir / "comparison_with_phase2.csv", index=False)
        (out_dir / "run_info.json").write_text(
            json.dumps(run_info, indent=2), encoding="utf-8")

    return {
        "model": model,
        "summary": summary_df,
        "best_experiment": best_row,
        "best_config": best_cfg,
        "history": best_history,
        "metrics": eval_out["metrics"],
        "per_class": eval_out["per_class"],
        "top_confusions": eval_out["top_confusions"],
        "confusion_matrix": eval_out["confusion_matrix"],
        "confusion_matrix_normalized": eval_out["confusion_matrix_normalized"],
        "roc_data": eval_out["roc_data"],
        "predictions": eval_out["predictions"],
        "figures": figures,
        "y_true": eval_out["y_true"],
        "y_pred": eval_out["y_pred"],
        "probs": eval_out["probs"],
        "split": split,
        "classes": class_names,
        "comparison": comparison,
        "run_info": run_info,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 3 - Improved CNN: hyperparameter tuning & test evaluation")
    parser.add_argument("--epochs", type=int, default=None,
                        help="epochs per experiment (default: config.PHASE3_EPOCHS)")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--no-resume", action="store_true",
                        help="retrain every experiment from scratch")
    parser.add_argument("--no-save", action="store_true",
                        help="do not write outputs/phase3")
    args = parser.parse_args(argv)

    res = run_phase3(epochs=args.epochs, device=args.device,
                     resume=not args.no_resume, save_outputs=not args.no_save)

    print()
    print(res["summary_text"])
    print()
    cols = ["name", "optimizer", "lr", "batch_size", "dropout",
            "weight_decay", "augment", "best_epoch", "best_val_acc",
            "best_val_loss"]
    print(res["summary"][cols].to_string(index=False))
    print()
    print("Comparison with Phase 2 baseline:")
    print(res["comparison"].to_string(index=False))
    print()
    print(res["metrics"].to_string(index=False))
    print()
    print("Most frequent confusions (true -> predicted):")
    print(res["top_confusions"].head(10).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
