"""
Phase 2 — CNN baseline: design, training & evaluation on Public Figures.

What this phase does (matching the assignment):

* A CNN designed **from scratch** (no pretrained weights) with several
  convolution + ReLU layers and a classification head, having fewer than
  **1,000,000** trainable parameters (``BaselineCNN`` in :mod:`src.model`).
* Trained only on the Public Figures *train* split; evaluated on the
  *validation* split after every epoch.  Train/validation loss and accuracy
  are recorded per epoch and plotted.  To keep the comparison with Phase 3
  fair, the baseline uses the **same training policy as Phase 3**: up to
  ``config.PHASE2_MAX_EPOCHS = 100`` epochs with early stopping on
  ``val_acc`` (``min_delta = 0.003``, ``patience = 8``, restore the best
  validation checkpoint).
* **No** overfitting-prevention techniques are used: no data augmentation, no
  dropout, no weight decay, no BatchNorm.  This is the deliberate baseline that
  Phase 3 will compare improved models against.
* The best checkpoint (highest validation accuracy, ties broken by lower
  validation loss) is evaluated on the *test* split: accuracy, precision,
  recall, F1-score, ROC-AUC (one-vs-rest), confusion matrix, ROC curves and
  sample test images with true / predicted labels.

The training loop, metric computation and test-artifact helpers live in
:mod:`src.engine` and are shared with Phase 3.

Outputs are written to ``outputs/phase2/``::

    best_model.pt                  best checkpoint (state_dict + metadata)
    last_checkpoint.pt             last epoch (for resuming a disconnected runtime)
    training_history.csv           per-epoch train/val loss & accuracy
    training_curves.png            loss & accuracy curves
    architecture.txt               model layers + trainable parameter count
    metrics.csv                    test-set metrics summary
    per_class_metrics.csv          per-class precision / recall / F1 / AUC
    top_confusions.csv             most frequent (true -> predicted) confusions
    confusion_matrix.csv           raw counts (+ *_normalized.csv)
    confusion_matrix.png           row-normalised confusion matrix
    roc_curves.png                 macro/micro/per-class one-vs-rest ROC curves
    sample_predictions.png         test images with true & predicted labels
    misclassified.png              most confident misclassifications
    misclassified_reference.png    misclassified image beside the predicted person
    test_predictions.csv           per-sample test predictions & confidences
    run_info.json                  all settings, parameter count, timings

Run as a script::

    python -m src.phase2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch.nn as nn

from . import config, data, viz
from .model import BaselineCNN, count_parameters, model_summary_text
# Re-export the engine helpers so existing ``from src.phase2 import ...`` imports
# keep working and Phase 2/3 share exactly the same implementations.
from .engine import (  # noqa: F401
    compute_metrics,
    evaluate_loss_acc,
    evaluate_model_on_test,
    fit_model,
    get_device,
    make_optimizer,
    predict_loader,
    set_seed,
    train_one_epoch,
)


# ---------------------------------------------------------------------------
# Phase 2 pipeline
# ---------------------------------------------------------------------------
def run_phase2(epochs=None, lr=None, batch_size=None, optimizer_name=None,
               device=None, resume=True, save_outputs=True, seed=None,
               num_workers=None, early_stopping=None):
    """
    Train the baseline CNN on Public Figures and evaluate it on the test set.

    Parameters default to the values in :mod:`src.config`.  *epochs* is the
    maximum number of epochs (default ``config.PHASE2_MAX_EPOCHS = 100``) and
    *early_stopping* defaults to the same policy as Phase 3
    (``config.PHASE2_EARLY_STOPPING``: monitor ``val_acc``, ``min_delta = 0.003``,
    ``patience = 8``); pass ``early_stopping=False`` to disable it.
    With ``resume=True`` (default) an existing ``outputs/phase2/last_checkpoint.pt``
    is resumed when the hyperparameters match (useful when a Colab runtime
    disconnects); pass ``resume=False`` to train from scratch.

    Returns a dict with the trained ``model``, ``history``, ``metrics``,
    ``per_class``, ``top_confusions``, ``predictions``, ``figures``,
    ``run_info``, ``summary_text`` and the test-set arrays.
    """
    epochs = config.PHASE2_EPOCHS if epochs is None else int(epochs)
    lr = config.PHASE2_LR if lr is None else float(lr)
    batch_size = config.PHASE2_BATCH_SIZE if batch_size is None else int(batch_size)
    optimizer_name = (config.PHASE2_OPTIMIZER if optimizer_name is None
                      else str(optimizer_name)).lower()
    seed = config.SEED if seed is None else int(seed)
    num_workers = config.NUM_WORKERS if num_workers is None else int(num_workers)
    weight_decay = float(config.PHASE2_WEIGHT_DECAY)
    if early_stopping is None:
        early_stopping = dict(config.PHASE2_EARLY_STOPPING)

    if not Path(config.PUBLIC_FIGURES_DIR).is_dir():
        raise FileNotFoundError(
            f"Public Figures dataset not found at {config.PUBLIC_FIGURES_DIR!r}. "
            "Run the dataset cell of notebooks/project_colab.ipynb first.")

    dev = get_device(device)
    out_dir = Path(config.PHASE2_OUTPUT_DIR)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data (deterministic split from Phase 1, no augmentation) --------
    set_seed(seed)
    split = data.split_public_figures(seed=seed)
    class_names = split["classes"]
    n_classes = len(class_names)
    train_loader, val_loader, test_loader = data.build_loaders(
        split, batch_size=batch_size, num_workers=num_workers)

    # ---- model -----------------------------------------------------------
    model = BaselineCNN(num_classes=n_classes)
    n_params = count_parameters(model, trainable_only=True)
    if n_params >= config.PHASE2_MAX_PARAMS:
        raise ValueError(
            f"BaselineCNN has {n_params:,} trainable parameters, exceeding the "
            f"Phase 2 limit of {config.PHASE2_MAX_PARAMS:,}.")
    model.to(dev)

    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, optimizer_name, lr, weight_decay)

    run_meta = {
        "model": "BaselineCNN",
        "num_classes": int(n_classes),
        "trainable_params": int(n_params),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "optimizer": optimizer_name,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "img_size": int(config.IMG_SIZE),
    }
    resume_keys = ("seed", "batch_size", "optimizer", "lr", "weight_decay",
                   "img_size", "num_classes")

    # ---- train (optionally resuming) and restore the best checkpoint ----
    fit = fit_model(
        model, train_loader, val_loader, criterion, optimizer, dev, epochs,
        run_meta=run_meta, resume_keys=resume_keys, resume=resume,
        save_dir=out_dir if save_outputs else None,
        early_stopping=early_stopping)
    history = fit["history"]
    best_epoch = fit["best_epoch"]
    best_val_loss = fit["best_val_loss"]
    best_val_acc = fit["best_val_acc"]

    # ---- test-set evaluation --------------------------------------------
    eval_out, test_figures = evaluate_model_on_test(
        model, test_loader, criterion, dev, class_names,
        paths=split["X_test"], seed=seed,
        title_prefix="Baseline CNN", test_title="Public Figures test",
        out_dir=out_dir if save_outputs else None,
        reference_root=config.PUBLIC_FIGURES_DIR, reference_split="test")
    test_loss = eval_out["test_loss"]
    test_acc = eval_out["test_acc"]

    figures = {
        "training_curves": viz.plot_training_curves(
            history, title="Baseline CNN - training curves (Public Figures)"),
        **test_figures,
    }

    # ---- run info / summary ---------------------------------------------
    total_train_time = float(history["epoch_time_sec"].sum()) if len(history) else 0.0
    epochs_completed = int(history["epoch"].max()) if len(history) else 0

    run_info = dict(run_meta)
    early_stop = fit.get("early_stopping")
    run_info.update({
        "epochs_requested": int(epochs),
        "max_epochs": int(fit.get("max_epochs", epochs)),
        "epochs_completed": epochs_completed,
        "epochs_this_run": int(fit["epochs_this_run"]),
        "early_stopping": early_stop,
        "stopped_early": bool(fit.get("stopped_early", False)),
        "stopped_epoch": fit.get("stopped_epoch"),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "train_samples": int(len(split["X_train"])),
        "val_samples": int(len(split["X_val"])),
        "test_samples": int(len(split["X_test"])),
        "total_training_time_sec": round(total_train_time, 2),
        "device": str(dev),
        "output_dir": str(out_dir),
    })

    summary_text = "\n".join([
        "Phase 2 - Baseline CNN summary",
        "Model                  : BaselineCNN (from scratch, no pretrained weights)",
        f"Trainable parameters   : {n_params:,}  (limit: {config.PHASE2_MAX_PARAMS:,})",
        f"Device                 : {dev}",
        f"Data                   : Public Figures | {len(split['X_train'])} train / "
        f"{len(split['X_val'])} val / {len(split['X_test'])} test",
        f"Optimizer / lr         : {optimizer_name} / {lr:g}",
        f"Batch size             : {batch_size}",
        f"Epochs completed       : {epochs_completed} (requested {epochs})",
        "Training policy        : max "
        + f"{epochs} epochs"
        + (f", early stopping on {early_stop.get('monitor')} "
           f"(min_delta={early_stop.get('min_delta')}, "
           f"patience={early_stop.get('patience')})" if early_stop else "")
        + (f" - stopped at epoch {fit.get('stopped_epoch')}"
           if fit.get("stopped_early") else ""),
        f"Best epoch             : {best_epoch} | val loss {best_val_loss:.4f} | "
        f"val acc {best_val_acc * 100:.2f}%",
        f"Test loss              : {test_loss:.4f}",
        f"Test accuracy          : {test_acc * 100:.2f}%",
        f"Total training time    : {total_train_time:.1f} s",
    ])

    # ---- save remaining artifacts ---------------------------------------
    if save_outputs:
        history.to_csv(out_dir / "training_history.csv", index=False)
        (out_dir / "architecture.txt").write_text(
            model_summary_text(model), encoding="utf-8")
        (out_dir / "run_info.json").write_text(
            json.dumps(run_info, indent=2), encoding="utf-8")
        figures["training_curves"].savefig(
            out_dir / "training_curves.png", dpi=150, bbox_inches="tight")

    return {
        "model": model,
        "history": history,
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
        "run_info": run_info,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 2 - Baseline CNN: train & evaluate on Public Figures")
    parser.add_argument("--epochs", type=int, default=None,
                        help="maximum number of epochs (default: config.PHASE2_EPOCHS; "
                             "early stopping usually ends earlier)")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="disable early stopping and train for all --epochs")
    parser.add_argument("--lr", type=float, default=None, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="mini-batch size")
    parser.add_argument("--optimizer", type=str, default=None,
                        choices=["adam", "adamw", "sgd"])
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--no-resume", action="store_true",
                        help="ignore any checkpoint in outputs/phase2 and train from scratch")
    parser.add_argument("--no-save", action="store_true",
                        help="do not write outputs/phase2")
    args = parser.parse_args(argv)

    res = run_phase2(
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        optimizer_name=args.optimizer, device=args.device,
        resume=not args.no_resume, save_outputs=not args.no_save,
        early_stopping=False if args.no_early_stopping else None)

    print()
    print(res["summary_text"])
    print()
    print(res["metrics"].to_string(index=False))
    print()
    print("Most frequent confusions (true -> predicted):")
    print(res["top_confusions"].head(10).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
