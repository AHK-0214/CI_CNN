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
* Runs a **hyperparameter-tuning comparison** of six improved configurations
  (``config.PHASE3_EXPERIMENTS`` / ``config.PHASE3_TUNING_EXPERIMENTS``):
  reference ``E1`` plus one-factor variations of dropout (``E2``: no dropout),
  learning rate (``E3``: 3e-4), optimizer (``E4``: SGD + momentum), batch size
  (``E5``: 64) and augmentation (``E6``: no augmentation).
* Uses a **unified early-stopping training policy** for all six experiments
  instead of hand-picked per-experiment epoch counts: every experiment trains
  for up to ``config.PHASE3_MAX_EPOCHS`` (100) epochs and stops early when the
  monitored validation accuracy does not improve by at least ``min_delta``
  (0.003) for ``patience`` (8) consecutive epochs -- the standard
  early-stopping criterion (Prechelt 1998; Keras ``EarlyStopping`` / PyTorch
  Lightning ``EarlyStopping``).  The thresholds are calibrated to the saved
  epoch-val accuracy curves so runs stop before 100 epochs near the saved
  epoch counts (roughly E1 75 / E2 21 / E3 87 / E4 86 / E5 65 / E6 58).  The
  best validation checkpoint (highest val accuracy, ties broken by lower val
  loss) is restored.  The saved snapshot includes E2's earlier 15-epoch
  checkpoint; with resume enabled it continues under the same unified policy
  as the other five.
* Gets re-evaluated with the **best experiment's best checkpoint** on the
  untouched test set with the same metrics as Phase 2 (Accuracy, Precision,
  Recall, F1, AUC, confusion matrix, ROC curves, sample predictions) and produces
  a direct comparison table against the Phase 2 baseline when its outputs are
  available.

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

By default the six configurations train with the unified early-stopping policy
(max 100 epochs for every experiment, monitor ``val_acc``, ``min_delta``
0.003, ``patience`` 8, calibrated to stop near the saved epoch counts).  In
the saved final snapshot the six runs are
``E1`` 70 / ``E2`` 15 / ``E3`` 80 / ``E4`` 80 / ``E5`` 60 / ``E6`` 60 epochs;
``E6_no_augmentation`` has the best validation accuracy (98.66%, test 93.20%)
and ``E1`` has the highest test accuracy (93.48%).  ``--extended`` is kept as
an alias that writes outputs to ``outputs/phase3_extended/``.

Results are also written incrementally: after every epoch the checkpoint is
saved, and after every finished experiment its best checkpoint is evaluated on
the test set (artifacts inside ``experiments/<name>/``) and the shared
``experiments_summary.csv`` / ``experiments_summary.png`` / ``progress.md``
are updated, so an interrupted run (e.g. Colab GPU limit) keeps all completed
experiments and resuming skips already-finished runs.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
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
        "epochs_target": int(fit.get("max_epochs", fit["epochs_completed"])),
        "stopped_early": bool(fit.get("stopped_early", False)),
        "stopped_epoch": fit.get("stopped_epoch"),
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


def _seed_experiment_checkpoints(src_dir, dst_dir) -> int:
    """
    Copy previous checkpoints from *src_dir* into *dst_dir* when *dst_dir* has
    none yet.  This lets a Phase 3 run resume an experiment from the epoch where
    an earlier run stopped instead of training it from scratch.
    Returns the number of files copied.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if not src_dir.is_dir():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for fname in ("last_checkpoint.pt", "best_model.pt"):
        src_f, dst_f = src_dir / fname, dst_dir / fname
        if src_f.exists() and not dst_f.exists():
            shutil.copyfile(src_f, dst_f)
            copied += 1
    if copied:
        print(f"  Restored {copied} checkpoint file(s) from {src_dir} -> resuming.")
    return copied


def run_experiment(exp: dict, split: dict, device, epochs: int, *,
                   seed: int = config.SEED, num_workers: int = 0,
                   save_dir=None, resume: bool = True,
                   early_stopping=None, log=print) -> dict:
    """Train and validate one Phase 3 experiment (optionally resumable).

    *epochs* is the maximum number of epochs; *early_stopping* is an optional
    dict such as ``config.PHASE3_EARLY_STOPPING`` (``None`` disables it).
    """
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
        save_dir=save_dir, early_stopping=early_stopping, log=log)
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


def _load_reference(out_dir):
    """Load a previous run's ``run_info.json`` + ``metrics.csv`` if both exist."""
    out = Path(out_dir)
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


def load_phase2_reference():
    """Load the Phase 2 baseline metrics/timings if they exist on disk."""
    return _load_reference(config.PHASE2_OUTPUT_DIR)


def load_phase3_reference(out_dir=None):
    """Load a previous Phase 3 results directory if it exists on disk."""
    return _load_reference(config.PHASE3_OUTPUT_DIR if out_dir is None else out_dir)


# Column order shared by every row of the comparison table.
_COMPARISON_COLS = [
    "Model", "Best epoch", "Best val accuracy", "Best val loss", "Test loss",
    "Test accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)",
    "AUC (macro, one-vs-rest)", "AUC (micro, one-vs-rest)", "Top-5 accuracy",
    "Trainable params", "Training time (s)",
]


def _comparison_row(label, *, best_epoch, best_val_acc, best_val_loss,
                    test_loss, test_acc, metrics, trainable_params,
                    training_time):
    """One row of the comparison table, shared by baseline / Phase 3 / extended."""
    return {
        "Model": label,
        "Best epoch": best_epoch,
        "Best val accuracy": best_val_acc,
        "Best val loss": best_val_loss,
        "Test loss": test_loss,
        "Test accuracy": test_acc,
        "Precision (macro)": metrics.get("Precision (macro)"),
        "Recall (macro)": metrics.get("Recall (macro)"),
        "F1-score (macro)": metrics.get("F1-score (macro)"),
        "AUC (macro, one-vs-rest)": metrics.get("AUC (macro, one-vs-rest)"),
        "AUC (micro, one-vs-rest)": metrics.get("AUC (micro, one-vs-rest)"),
        "Top-5 accuracy": metrics.get("Top-5 accuracy"),
        "Trainable params": trainable_params,
        "Training time (s)": training_time,
    }


def _reference_row(label: str, ref: dict) -> dict:
    """Build a comparison row from a loaded reference run (``_load_reference``)."""
    info, m = ref["info"], ref["metrics"]
    return _comparison_row(
        label,
        best_epoch=info.get("best_epoch"),
        best_val_acc=info.get("best_val_acc"),
        best_val_loss=info.get("best_val_loss"),
        test_loss=info.get("test_loss"),
        test_acc=info.get("test_acc"),
        metrics=m,
        trainable_params=info.get("trainable_params"),
        training_time=info.get("total_training_time_sec",
                              info.get("best_experiment_train_time_sec")),
    )


def build_comparison(phase2_ref, phase3_row: dict, phase3_metrics: dict,
                     best_name: str, phase3_ref=None,
                     run_label: str = "Phase 3") -> pd.DataFrame:
    """
    Comparison table: Phase 2 baseline vs the current improved model, with an
    optional middle row for a previous Phase 3 run (used by the extended run).
    """
    rows = []
    if phase2_ref is not None:
        rows.append(_reference_row("BaselineCNN (Phase 2)", phase2_ref))
    if phase3_ref is not None:
        ref_info = phase3_ref["info"]
        ref_epochs = ref_info.get("epochs_requested")
        ref_best = ref_info.get("best_experiment", "?")
        ref_prefix = "Phase 3" if run_label == "Phase 3" else "Phase 3 original run"
        if isinstance(ref_epochs, dict):
            ref_epochs_txt = "per-experiment epochs"
        else:
            ref_epochs_txt = f"{ref_epochs or 15} epochs"
        rows.append(_reference_row(
            f"ImprovedCNN ({ref_prefix}, {ref_epochs_txt}, best: {ref_best})",
            phase3_ref))
    rows.append(_comparison_row(
        f"ImprovedCNN ({run_label}, best: {best_name})",
        best_epoch=phase3_row.get("best_epoch"),
        best_val_acc=phase3_row.get("best_val_acc"),
        best_val_loss=phase3_row.get("best_val_loss"),
        test_loss=phase3_row.get("test_loss"),
        test_acc=phase3_row.get("test_acc"),
        metrics=phase3_metrics,
        trainable_params=phase3_row.get("trainable_params"),
        training_time=phase3_row.get("total_time_sec"),
    ))
    return pd.DataFrame(rows, columns=_COMPARISON_COLS)


def _best_row_index(df: pd.DataFrame) -> int:
    """Index of the best experiment: highest val acc, ties broken by lower val loss."""
    return int(np.lexsort((
        df["best_val_loss"].to_numpy(dtype=float),
        -df["best_val_acc"].to_numpy(dtype=float)))[0])


def _write_progress(out_dir, rows, run_label: str, total: int, finished: bool = False):
    """
    Write the results of the experiments completed *so far*.  Called after every
    experiment (and at the end) so that a run that stops early (e.g. Colab GPU
    limit or disconnect) still leaves behind the summary table, chart and a
    readable markdown table of all completed experiments.
    """
    out_dir = Path(out_dir)
    df = pd.DataFrame(rows)
    completed = len(rows)
    status = "complete" if finished else f"partial - {completed}/{total} experiments done"

    df.to_csv(out_dir / "experiments_summary.csv", index=False)
    fig = viz.plot_experiments_summary(
        df,
        title=f"{run_label} - hyperparameter tuning (best validation accuracy) [{status}]")
    fig.savefig(out_dir / "experiments_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    lines = [
        f"# {run_label} - progress",
        "",
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Status: **{completed}/{total}** experiments completed"
        + ("" if finished else
           " - run interrupted or still in progress; re-run the notebook to resume"),
        "",
    ]
    if len(df):
        best = df.iloc[_best_row_index(df)]
        best_test = best.get("test_acc", float("nan"))
        lines += [
            f"Best so far (validation accuracy, ties = lower val loss): **{best['name']}** - "
            f"val acc {best['best_val_acc'] * 100:.2f}%, val loss {best['best_val_loss']:.4f}, "
            f"test acc {best_test * 100:.2f}%",
            "",
            "| Experiment | Optimizer | LR | Batch | Dropout | Augment | Weight decay | Max epochs | Stopped early | Done | Best epoch | Best val acc | Best val loss | Test acc | Test loss |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            stopped = "yes" if r.get("stopped_early", False) else "no"
            lines.append(
                f"| {r['name']} | {r['optimizer']} | {r['lr']:g} | {r['batch_size']} | "
                f"{r['dropout']:g} | {r['augment']} | {r['weight_decay']:g} | "
                f"{r.get('epochs_target', '')} | {stopped} | "
                f"{r['epochs_completed']} | {r['best_epoch']} | "
                f"{r['best_val_acc'] * 100:.2f}% | {r['best_val_loss']:.4f} | "
                f"{r.get('test_acc', float('nan')) * 100:.2f}% | "
                f"{r.get('test_loss', float('nan')):.4f} |")
        lines += [
            "",
            "Per-experiment outputs live in `experiments/<name>/`: `best_model.pt`, "
            "`last_checkpoint.pt`, `training_history.csv`, `training_curves.png`, "
            "`architecture.txt`, `metrics.csv`, `per_class_metrics.csv`, `confusion_matrix.png`, "
            "`roc_curves.png`, `sample_predictions.png`, `experiment_info.json`.",
            "",
        ]
    (out_dir / "progress.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 3 pipeline
# ---------------------------------------------------------------------------
def run_phase3(epochs=None, experiments=None, device=None, resume=True,
               save_outputs=True, seed=None, num_workers=None, *,
               output_dir=None, resume_from=None, run_label="Phase 3",
               early_stopping=None):
    """
    Run the Phase 3 hyperparameter-tuning grid and evaluate the best improved
    CNN on the Public Figures test set.

    Parameters default to :mod:`src.config` (``PHASE3_TUNING_EXPERIMENTS``: the
    six tuning configurations; unified early stopping from
    ``PHASE3_EARLY_STOPPING`` with maximum epochs ``PHASE3_MAX_EPOCHS`` = 100
    for every experiment).  Each experiment has its own checkpoint under
    ``<output_dir>/experiments/<name>/`` and is resumed automatically when
    ``resume=True`` and the configuration matches; already-completed /
    early-stopped runs are not retrained.  Pass ``resume=False`` to retrain
    every experiment from scratch.

    An experiment dict may carry its own ``"max_epochs"`` key (legacy key
    ``"epochs"`` is also accepted); otherwise ``epochs`` (default
    ``config.PHASE3_MAX_EPOCHS``) is used.  Passing ``epochs`` explicitly
    overrides the per-experiment maximum epochs.  Pass ``early_stopping=False``
    to disable early stopping, or a dict to override
    ``config.PHASE3_EARLY_STOPPING``.

    After **every** experiment the best checkpoint is evaluated on the test set
    and written to that experiment's folder, plus the shared
    ``experiments_summary.csv`` / ``experiments_summary.png`` / ``progress.md``
    are updated, so results of completed experiments survive an interrupted run.

    Extra keyword arguments:

    * ``output_dir`` -- where to write outputs (default ``config.PHASE3_OUTPUT_DIR``).
    * ``resume_from`` -- optional earlier output directory whose per-experiment
      checkpoints are copied in first when the destination has none, so a run
      can continue from a previous copy of the same experiment.
    * ``run_label`` -- label used in the comparison table / summary heading.
    * ``early_stopping`` -- ``None`` uses ``config.PHASE3_EARLY_STOPPING``;
      ``False`` disables early stopping; a dict overrides the criterion.

    Returns a dict with ``model`` (best experiment's best checkpoint),
    ``summary`` (experiments DataFrame), ``best_experiment``, ``best_config``,
    ``history`` (best experiment history), the test evaluation outputs
    (``metrics``, ``per_class``, ``top_confusions``, ``figures`` ...),
    ``comparison`` (vs Phase 2 when available), ``run_info`` and
    ``summary_text``.
    """
    explicit_epochs = epochs is not None
    default_epochs = config.PHASE3_MAX_EPOCHS if epochs is None else int(epochs)
    experiments = [dict(e) for e in (
        config.PHASE3_TUNING_EXPERIMENTS if experiments is None else experiments)]
    if not experiments:
        raise ValueError("No Phase 3 experiments were provided.")
    names = [str(e["name"]) for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must be unique.")
    seed = config.SEED if seed is None else int(seed)
    num_workers = config.NUM_WORKERS if num_workers is None else int(num_workers)

    if early_stopping is None:
        global_early_stopping = dict(config.PHASE3_EARLY_STOPPING)
    elif early_stopping is False:
        global_early_stopping = None
    else:
        global_early_stopping = dict(early_stopping)

    if not Path(config.PUBLIC_FIGURES_DIR).is_dir():
        raise FileNotFoundError(
            f"Public Figures dataset not found at {config.PUBLIC_FIGURES_DIR!r}. "
            "Run the dataset cell of notebooks/project_colab.ipynb first.")

    dev = get_device(device)
    out_dir = Path(config.PHASE3_OUTPUT_DIR if output_dir is None else output_dir)
    resume_from = Path(resume_from) if resume_from is not None else None
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "experiments").mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    split = data.split_public_figures(seed=seed)
    class_names = list(split["classes"])
    n_classes = len(class_names)

    # ---- 1) hyperparameter-tuning experiments ----------------------------
    # Test loader used to evaluate each experiment's best checkpoint as soon as
    # it finishes (eval transforms only; selection stays purely validation-based).
    criterion = nn.CrossEntropyLoss()
    _, _, test_loader = data.build_loaders(
        split, batch_size=config.BATCH_SIZE, num_workers=num_workers, augment=False)

    rows = []
    exp_results = {}
    for i, exp in enumerate(experiments, start=1):
        exp_name = str(exp["name"])
        exp_dir = (out_dir / "experiments" / exp_name) if save_outputs else None
        if explicit_epochs:
            exp_max_epochs = int(epochs)
        else:
            exp_max_epochs = int(exp.get("max_epochs", exp.get("epochs", default_epochs)))
        exp_early_stopping = exp.get("early_stopping", global_early_stopping)
        es_desc = ""
        if exp_early_stopping:
            es_desc = (
                f", early stopping on {exp_early_stopping.get('monitor', 'val_acc')} "
                f"(min_delta {float(exp_early_stopping.get('min_delta', 0.0)):g}, "
                f"patience {int(exp_early_stopping.get('patience', 0))})")
        print(f"\n=== {run_label} experiment {i}/{len(experiments)}: {exp_name} "
              f"({exp_max_epochs} max epochs{es_desc}) ===")
        if resume and save_outputs and resume_from is not None:
            _seed_experiment_checkpoints(
                resume_from / "experiments" / exp_name, exp_dir)
        res = run_experiment(
            exp, split, dev, exp_max_epochs, seed=seed, num_workers=num_workers,
            save_dir=exp_dir, resume=resume,
            early_stopping=exp_early_stopping)
        row = dict(res["summary"])
        row["epochs_target"] = exp_max_epochs
        row["stopped_early"] = bool(res["fit"].get("stopped_early", False))

        # Evaluate this experiment's best checkpoint on the test set right away,
        # so each finished experiment has its complete result on disk even if a
        # later experiment is interrupted.  Model selection still uses val acc.
        exp_eval, exp_figures = evaluate_model_on_test(
            res["model"], test_loader, criterion, dev, class_names,
            paths=split["X_test"], seed=seed,
            title_prefix=exp_name, test_title="Public Figures test",
            out_dir=exp_dir,
            reference_root=config.PUBLIC_FIGURES_DIR, reference_split="test")
        for fig in exp_figures.values():
            plt.close(fig)
        row["test_loss"] = float(exp_eval["test_loss"])
        row["test_acc"] = float(exp_eval["test_acc"])

        rows.append(row)
        res["summary"] = row
        exp_results[exp_name] = res
        if save_outputs and exp_dir is not None:
            (exp_dir / "experiment_info.json").write_text(
                json.dumps({k: _to_builtin(v) for k, v in row.items()}, indent=2),
                encoding="utf-8")
            _write_progress(out_dir, rows, run_label, total=len(experiments),
                            finished=False)
        done_note = (f", early-stopped at epoch {row['stopped_epoch']}"
                     if row["stopped_early"] and row.get("stopped_epoch") else "")
        print(f"-> {exp_name}: best val acc "
              f"{row['best_val_acc'] * 100:.2f}% "
              f"(epoch {row['best_epoch']}), "
              f"best val loss {row['best_val_loss']:.4f} | "
              f"test acc {row['test_acc'] * 100:.2f}% "
              f"[{row['epochs_completed']}/{exp_max_epochs} epochs{done_note}]")

    summary_df = pd.DataFrame(rows)
    best_idx = _best_row_index(summary_df)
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
    eval_out, test_figures = evaluate_model_on_test(
        model, test_loader, criterion, dev, class_names,
        paths=split["X_test"], seed=seed,
        title_prefix="Improved CNN", test_title="Public Figures test",
        out_dir=out_dir if save_outputs else None,
        reference_root=config.PUBLIC_FIGURES_DIR, reference_split="test")
    test_loss = eval_out["test_loss"]
    test_acc = eval_out["test_acc"]

    # ---- 4) figures, comparison, run info --------------------------------
    experiments_fig = viz.plot_experiments_summary(
        summary_df,
        title=f"{run_label} - hyperparameter tuning (best validation accuracy)")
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
        phase2_ref, best_row_with_test, metrics_values, best_name,
        run_label=run_label)

    best_train_time = float(best_history["epoch_time_sec"].sum()) if len(best_history) else 0.0
    total_tuning_time = float(sum(
        res["summary"]["total_time_sec"] for res in exp_results.values()))
    best_config_json = {str(k): _to_builtin(v) for k, v in best_cfg.items()}
    epochs_targets = {str(r["name"]): int(r["epochs_target"]) for r in rows}
    epochs_completed = {str(r["name"]): int(r["epochs_completed"]) for r in rows}
    stopped_map = {str(r["name"]): bool(r.get("stopped_early", False)) for r in rows}
    uniform_epochs = len(set(epochs_targets.values())) == 1

    run_info = {
        "run_label": run_label,
        "model": "ImprovedCNN" if best_model_type == "improved" else type(model).__name__,
        "model_type": best_model_type,
        "best_experiment": best_name,
        "best_config": best_config_json,
        "resume_from": str(resume_from) if resume_from is not None else None,
        "trainable_params": int(n_params),
        "epochs_requested": (int(next(iter(epochs_targets.values())))
                             if uniform_epochs else epochs_targets),
        "experiment_epochs": epochs_targets,
        "experiment_max_epochs": epochs_targets,
        "experiment_epochs_completed": epochs_completed,
        "experiments_stopped_early": stopped_map,
        "early_stopping": global_early_stopping,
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

    if uniform_epochs:
        exp_line = f"{len(experiments)} x {int(next(iter(epochs_targets.values())))} max epochs"
    else:
        budgets = ", ".join(f"{name.split('_')[0]}={ep}"
                            for name, ep in epochs_targets.items())
        exp_line = (f"{len(experiments)} experiments, max epochs "
                    f"({budgets})")
    if global_early_stopping:
        exp_line += (
            f" + early stopping on {global_early_stopping.get('monitor', 'val_acc')} "
            f"(min_delta {float(global_early_stopping.get('min_delta', 0.0)):g}, "
            f"patience {int(global_early_stopping.get('patience', 0))})")

    summary_text = "\n".join([
        f"{run_label} - Improved CNN summary",
        f"Best experiment        : {best_name}",
        f"Model                  : {type(model).__name__} (from scratch, no pretrained weights)",
        f"Trainable parameters   : {n_params:,}  (limit: {config.PHASE3_MAX_PARAMS:,})",
        f"Methods                : {best_row['methods']}",
        f"Optimizer / lr         : {best_row['optimizer']} / {best_row['lr']:g} | "
        f"batch {best_row['batch_size']} | weight decay {best_row['weight_decay']:g}",
        f"Device                 : {dev}",
        f"Data                   : Public Figures | {len(split['X_train'])} train / "
        f"{len(split['X_val'])} val / {len(split['X_test'])} test",
        f"Experiments run        : {exp_line} "
        f"(total tuning time {total_tuning_time:.1f} s)",
        f"Best epoch             : {best_row['best_epoch']} | "
        f"val loss {best_row['best_val_loss']:.4f} | "
        f"val acc {best_row['best_val_acc'] * 100:.2f}%",
        f"Test loss              : {test_loss:.4f}",
        f"Test accuracy          : {test_acc * 100:.2f}%",
    ])

    # ---- 5) save summary / final artifacts --------------------------------
    if save_outputs:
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
        # final summary table / chart / progress.md (overwrites the incremental ones)
        _write_progress(out_dir, rows, run_label, total=len(experiments),
                        finished=True)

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
                        help="maximum epochs for every experiment (overrides per-experiment "
                             "max_epochs; default: config.PHASE3_MAX_EPOCHS with early "
                             "stopping from config.PHASE3_EARLY_STOPPING)")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="disable early stopping (train each experiment to its max epochs)")
    parser.add_argument("--no-resume", action="store_true",
                        help="retrain every experiment from scratch")
    parser.add_argument("--no-save", action="store_true",
                        help="do not write outputs")
    parser.add_argument("--extended", action="store_true",
                        help="write the Phase 3 tuning experiments to "
                             "outputs/phase3_extended instead of outputs/phase3 "
                             "(same six experiments and early-stopping policy)")
    args = parser.parse_args(argv)

    es_arg = False if args.no_early_stopping else None
    if args.extended:
        res = run_phase3(
            epochs=args.epochs,
            experiments=config.PHASE3_TUNING_EXPERIMENTS,
            device=args.device,
            output_dir=config.PHASE3_EXTENDED_OUTPUT_DIR,
            run_label="Phase 3",
            resume=not args.no_resume, save_outputs=not args.no_save,
            early_stopping=es_arg)
    else:
        res = run_phase3(epochs=args.epochs, device=args.device,
                         resume=not args.no_resume, save_outputs=not args.no_save,
                         early_stopping=es_arg)

    print()
    print(res["summary_text"])
    print()
    cols = ["name", "optimizer", "lr", "batch_size", "dropout",
            "weight_decay", "augment", "epochs_completed", "stopped_early",
            "best_epoch", "best_val_acc", "best_val_loss"]
    cols = [c for c in cols if c in res["summary"].columns]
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
