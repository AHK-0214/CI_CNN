"""
Phase 2 — CNN baseline: design, training & evaluation on Public Figures.

What this phase does (matching the assignment):

* A CNN designed **from scratch** (no pretrained weights) with several
  convolution + ReLU layers and a classification head, having fewer than
  **1,000,000** trainable parameters (``BaselineCNN`` in :mod:`src.model`).
* Trained only on the Public Figures *train* split; evaluated on the
  *validation* split after every epoch.  Train/validation loss and accuracy
  are recorded per epoch and plotted.
* **No** overfitting-prevention techniques are used: no data augmentation, no
  dropout, no weight decay, no BatchNorm.  This is the deliberate baseline that
  Phase 3 will compare improved models against.
* The best checkpoint (highest validation accuracy, ties broken by lower
  validation loss) is evaluated on the *test* split: accuracy, precision,
  recall, F1-score, ROC-AUC (one-vs-rest), confusion matrix, ROC curves and
  sample test images with true / predicted labels.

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
    test_predictions.csv           per-sample test predictions & confidences
    run_info.json                  all settings, parameter count, timings

Run as a script::

    python -m src.phase2
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config, data, viz
from .model import BaselineCNN, count_parameters, model_summary_text


# ---------------------------------------------------------------------------
# Reproducibility / device / optimizer helpers
# ---------------------------------------------------------------------------
def set_seed(seed=None):
    seed = config.SEED if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device=None):
    if device is None:
        device = config.PHASE2_DEVICE
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def make_optimizer(model, name=None, lr=None, weight_decay=None):
    name = (config.PHASE2_OPTIMIZER if name is None else str(name)).lower()
    lr = config.PHASE2_LR if lr is None else float(lr)
    wd = config.PHASE2_WEIGHT_DECAY if weight_decay is None else float(weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name!r} (supported: 'adam', 'sgd')")


# ---------------------------------------------------------------------------
# Train / evaluate loops
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    """One full pass over *loader*; returns ``(mean_loss, accuracy)``."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels_dev)
        loss.backward()
        optimizer.step()

        batch = labels.size(0)
        total_loss += float(loss.item()) * batch
        correct += int((logits.argmax(dim=1) == labels_dev).sum().item())
        total += batch
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate_loss_acc(model, loader, criterion, device):
    """Evaluation without gradients; returns ``{"loss", "accuracy"}``."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels_dev)

            batch = labels.size(0)
            total_loss += float(loss.item()) * batch
            correct += int((logits.argmax(dim=1) == labels_dev).sum().item())
            total += batch
    return {"loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1)}


def predict_loader(model, loader, device, criterion=None):
    """
    Collect targets and class probabilities for the whole *loader*.

    Returns ``{"y_true": (N,), "probs": (N, C)}`` and, when *criterion* is
    given, also ``"loss"``.
    """
    model.eval()
    all_y, all_probs = [], []
    total_loss, total = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            logits = model(images)
            if criterion is not None:
                total_loss += float(criterion(logits, labels_dev).item()) * labels.size(0)
                total += labels.size(0)
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_y.append(labels.numpy())

    out = {
        "y_true": np.concatenate(all_y).astype(int),
        "probs": np.concatenate(all_probs),
    }
    if criterion is not None:
        out["loss"] = total_loss / max(total, 1)
    return out


# ---------------------------------------------------------------------------
# Test-set metrics + ROC data
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, probs, class_names):
    """
    Compute multiclass evaluation metrics and ROC data.

    Returns ``(metrics_df, per_class_df, cm, cm_normalized, roc_data)``.
    Precision / recall / F1 are reported both macro and weighted; AUC is the
    one-vs-rest AUC (macro = unweighted mean over classes, micro = pooled).
    """
    from sklearn.metrics import (accuracy_score, auc, confusion_matrix,
                                 precision_recall_fscore_support, roc_curve)
    from sklearn.preprocessing import label_binarize

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    # ---- basic classification metrics -----------------------------------
    acc = float(accuracy_score(y_true, y_pred))
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    p_macro, r_macro, f_macro = float(np.mean(p_c)), float(np.mean(r_c)), float(np.mean(f_c))
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    top_k = min(5, n_classes)
    topk_idx = np.argsort(-probs, axis=1)[:, :top_k]
    top5_acc = float(np.mean(np.any(topk_idx == y_true[:, None], axis=1)))

    # ---- confusion matrix ------------------------------------------------
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                        where=row_sums != 0)

    # ---- one-vs-rest ROC curves & AUCs ----------------------------------
    y_bin = label_binarize(y_true, classes=labels)
    if y_bin.shape[1] == 1:  # binary edge case
        y_bin = np.hstack([1 - y_bin, y_bin])

    fpr_list, tpr_list, auc_per_class = [], [], []
    for i in range(n_classes):
        if y_bin[:, i].min() == y_bin[:, i].max():
            fpr_i = np.array([0.0, 1.0])
            tpr_i = np.array([0.0, 1.0])
            auc_i = float("nan")
        else:
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], probs[:, i])
            auc_i = float(auc(fpr_i, tpr_i))
        fpr_list.append(fpr_i)
        tpr_list.append(tpr_i)
        auc_per_class.append(auc_i)

    auc_per_class = np.asarray(auc_per_class, dtype=float)
    auc_macro = float(np.nanmean(auc_per_class))

    # macro-average ROC curve: average interpolated TPRs on a common FPR grid
    all_fpr = np.unique(np.concatenate(fpr_list))
    mean_tpr = np.zeros_like(all_fpr)
    n_valid = 0
    for i in range(n_classes):
        if np.isnan(auc_per_class[i]):
            continue
        mean_tpr += np.interp(all_fpr, fpr_list[i], tpr_list[i])
        n_valid += 1
    mean_tpr = mean_tpr / max(n_valid, 1)

    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), probs.ravel())
    auc_micro = float(auc(fpr_micro, tpr_micro))

    roc_data = {
        "macro": {"fpr": all_fpr, "tpr": mean_tpr, "auc": auc_macro},
        "micro": {"fpr": fpr_micro, "tpr": tpr_micro, "auc": auc_micro},
        "per_class": [
            {"name": class_names[i], "fpr": fpr_list[i], "tpr": tpr_list[i],
             "auc": float(auc_per_class[i])}
            for i in range(n_classes)
        ],
    }

    # ---- tables ----------------------------------------------------------
    metrics = pd.DataFrame([
        ("Accuracy", acc),
        ("Precision (macro)", p_macro),
        ("Recall (macro)", r_macro),
        ("F1-score (macro)", f_macro),
        ("AUC (macro, one-vs-rest)", auc_macro),
        ("AUC (micro, one-vs-rest)", auc_micro),
        ("Top-5 accuracy", top5_acc),
        ("Precision (weighted)", float(p_w)),
        ("Recall (weighted)", float(r_w)),
        ("F1-score (weighted)", float(f_w)),
    ], columns=["Metric", "Value"])
    metrics["Value"] = metrics["Value"].astype(float).round(4)

    per_class = pd.DataFrame({
        "Class": list(class_names),
        "Precision": p_c,
        "Recall": r_c,
        "F1-score": f_c,
        "Support": s_c,
        "AUC (OvR)": auc_per_class,
    })
    for col in ["Precision", "Recall", "F1-score", "AUC (OvR)"]:
        per_class[col] = per_class[col].astype(float).round(4)
    per_class["Support"] = per_class["Support"].astype(int)

    return metrics, per_class, cm, cm_norm, roc_data


# ---------------------------------------------------------------------------
# Phase 2 pipeline
# ---------------------------------------------------------------------------
def run_phase2(epochs=None, lr=None, batch_size=None, optimizer_name=None,
               device=None, resume=True, save_outputs=True, seed=None,
               num_workers=None):
    """
    Train the baseline CNN on Public Figures and evaluate it on the test set.

    Parameters default to the values in :mod:`src.config`.  With
    ``resume=True`` (default) an existing ``outputs/phase2/last_checkpoint.pt``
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

    # ---- training state (optionally resumed) ----------------------------
    history_cols = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                    "epoch_time_sec"]
    history_rows = []
    start_epoch = 1
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), 0
    best_state = None

    hist_csv = out_dir / "training_history.csv"
    best_ckpt_path = out_dir / "best_model.pt"
    last_ckpt_path = out_dir / "last_checkpoint.pt"

    if resume and save_outputs and last_ckpt_path.exists():
        try:
            ckpt = torch.load(last_ckpt_path, map_location=dev, weights_only=False)
            saved_meta = ckpt.get("config", {})
            same_setup = all(saved_meta.get(k) == run_meta[k] for k in resume_keys)
            if same_setup:
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(dev)
                history_rows = list(ckpt["history"])
                start_epoch = int(ckpt["epoch"]) + 1
                best_val_acc = float(ckpt["best_val_acc"])
                best_val_loss = float(ckpt["best_val_loss"])
                best_epoch = int(ckpt["best_epoch"])
                print(f"Resuming from {last_ckpt_path}: epoch {ckpt['epoch']} done, "
                      f"best val acc {best_val_acc * 100:.2f}% (epoch {best_epoch}).")
            else:
                print("Existing checkpoint uses different hyperparameters -> "
                      "training from scratch.")
        except Exception as exc:  # corrupted / incompatible checkpoint
            print(f"Could not resume from {last_ckpt_path} ({exc}); "
                  "training from scratch.")

    # ---- training loop ---------------------------------------------------
    allowed_resume_epochs = start_epoch - 1
    if epochs < allowed_resume_epochs:
        print(f"Requested epochs={epochs} < already trained epochs={allowed_resume_epochs}; "
              "skipping training and evaluating the existing best checkpoint.")

    epochs_this_run = 0
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, dev)
        val_stats = evaluate_loss_acc(model, val_loader, criterion, dev)
        val_loss, val_acc = val_stats["loss"], val_stats["accuracy"]
        dt = time.time() - t0
        epochs_this_run += 1

        history_rows.append({
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "epoch_time_sec": float(dt),
        })

        improved = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc, best_val_loss, best_epoch = (
                float(val_acc), float(val_loss), int(epoch))
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            if save_outputs:
                torch.save({
                    "model_state_dict": best_state,
                    "epoch": int(epoch),
                    "val_loss": float(val_loss),
                    "val_accuracy": float(val_acc),
                    "config": run_meta,
                }, best_ckpt_path)

        if save_outputs:
            pd.DataFrame(history_rows, columns=history_cols).to_csv(hist_csv, index=False)
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": int(epoch),
                "best_epoch": int(best_epoch),
                "best_val_acc": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
                "history": history_rows,
                "config": run_meta,
            }, last_ckpt_path)

        mark = "  *best*" if improved else ""
        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"train loss {train_loss:.4f} acc {train_acc * 100:6.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc * 100:6.2f}% | "
              f"{dt:5.1f}s{mark}")

    history = pd.DataFrame(history_rows, columns=history_cols)

    # ---- restore the best checkpoint for test evaluation -----------------
    if save_outputs and best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        best_epoch = int(best_ckpt["epoch"])
        best_val_loss = float(best_ckpt["val_loss"])
        best_val_acc = float(best_ckpt["val_accuracy"])
    elif best_state is not None:
        model.load_state_dict(best_state)

    # ---- test-set evaluation --------------------------------------------
    test_out = predict_loader(model, test_loader, dev, criterion=criterion)
    y_true = test_out["y_true"]
    probs = test_out["probs"]
    y_pred = probs.argmax(axis=1).astype(int)
    test_loss = float(test_out["loss"])
    test_acc = float(np.mean(y_true == y_pred))

    metrics, per_class, cm, cm_norm, roc_data = compute_metrics(
        y_true, y_pred, probs, class_names)

    # most frequent confusions (off-diagonal cells of the confusion matrix)
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    order = np.argsort(off_diag.ravel())[::-1]
    confusion_rows = []
    for flat in order:
        i, j = divmod(int(flat), n_classes)
        if off_diag[i, j] <= 0:
            break
        confusion_rows.append({
            "True class": class_names[i],
            "Predicted class": class_names[j],
            "Count": int(off_diag[i, j]),
        })
        if len(confusion_rows) >= 15:
            break
    top_confusions = pd.DataFrame(
        confusion_rows, columns=["True class", "Predicted class", "Count"])

    X_test = split["X_test"]
    pred_df = pd.DataFrame({
        "path": list(X_test),
        "true_label": [class_names[int(i)] for i in y_true],
        "predicted_label": [class_names[int(i)] for i in y_pred],
        "confidence": np.round(probs.max(axis=1), 4),
        "correct": y_true == y_pred,
    })

    # ---- figures ---------------------------------------------------------
    figures = {}
    figures["training_curves"] = viz.plot_training_curves(
        history, title="Baseline CNN - training curves (Public Figures)")
    figures["confusion_matrix"] = viz.plot_confusion_matrix(
        cm, class_names,
        title="Baseline CNN - test confusion matrix (row-normalised)",
        normalize=True)
    figures["roc_curves"] = viz.plot_roc_curves(
        roc_data, title="Baseline CNN - test ROC curves (one-vs-rest)")

    def _prediction_items(indices):
        items = []
        for idx in indices:
            idx = int(idx)
            items.append({
                "path": X_test[idx],
                "true": class_names[int(y_true[idx])],
                "pred": class_names[int(y_pred[idx])],
                "confidence": float(probs[idx].max()),
                "correct": bool(y_true[idx] == y_pred[idx]),
            })
        return items

    rng = np.random.default_rng(seed)
    correct_idx = np.flatnonzero(y_true == y_pred)
    wrong_idx = np.flatnonzero(y_true != y_pred)

    if len(correct_idx):
        picks_c = rng.choice(correct_idx, size=min(8, len(correct_idx)), replace=False)
        picks_c = np.sort(picks_c)
    else:
        picks_c = np.array([], dtype=int)

    if len(wrong_idx):
        wrong_by_conf = wrong_idx[np.argsort(-probs[wrong_idx].max(axis=1))]
        picks_w = wrong_by_conf[:8]
    else:
        picks_w = np.array([], dtype=int)

    sample_picks = np.concatenate([picks_c, picks_w]).astype(int)
    figures["sample_predictions"] = viz.plot_predictions(
        _prediction_items(sample_picks),
        title="Public Figures test - sample predictions "
              "(green = correct, red = misclassified)")

    if len(wrong_idx):
        top_wrong = wrong_idx[np.argsort(-probs[wrong_idx].max(axis=1))][:12]
        figures["misclassified"] = viz.plot_predictions(
            _prediction_items(top_wrong),
            title="Public Figures test - most confident misclassifications")

    # ---- run info / summary ---------------------------------------------
    total_train_time = float(history["epoch_time_sec"].sum()) if len(history) else 0.0
    epochs_completed = int(history["epoch"].max()) if len(history) else 0

    run_info = dict(run_meta)
    run_info.update({
        "epochs_requested": int(epochs),
        "epochs_completed": epochs_completed,
        "epochs_this_run": int(epochs_this_run),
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
        f"Model                  : BaselineCNN (from scratch, no pretrained weights)",
        f"Trainable parameters   : {n_params:,}  (limit: {config.PHASE2_MAX_PARAMS:,})",
        f"Device                 : {dev}",
        f"Data                   : Public Figures | {len(split['X_train'])} train / "
        f"{len(split['X_val'])} val / {len(split['X_test'])} test",
        f"Optimizer / lr         : {optimizer_name} / {lr:g}",
        f"Batch size             : {batch_size}",
        f"Epochs completed       : {epochs_completed} (requested {epochs})",
        f"Best epoch             : {best_epoch} | val loss {best_val_loss:.4f} | "
        f"val acc {best_val_acc * 100:.2f}%",
        f"Test loss              : {test_loss:.4f}",
        f"Test accuracy          : {test_acc * 100:.2f}%",
        f"Total training time    : {total_train_time:.1f} s",
    ])

    # ---- save everything -------------------------------------------------
    if save_outputs:
        history.to_csv(hist_csv, index=False)
        (out_dir / "architecture.txt").write_text(
            model_summary_text(model), encoding="utf-8")
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        per_class.to_csv(out_dir / "per_class_metrics.csv", index=False)
        top_confusions.to_csv(out_dir / "top_confusions.csv", index=False)
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            out_dir / "confusion_matrix.csv")
        pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(
            out_dir / "confusion_matrix_normalized.csv")
        pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
        (out_dir / "run_info.json").write_text(
            json.dumps(run_info, indent=2), encoding="utf-8")
        for name, fig in figures.items():
            fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")

    return {
        "model": model,
        "history": history,
        "metrics": metrics,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_norm,
        "roc_data": roc_data,
        "predictions": pred_df,
        "figures": figures,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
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
                        help="total number of epochs (default: config.PHASE2_EPOCHS)")
    parser.add_argument("--lr", type=float, default=None, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="mini-batch size")
    parser.add_argument("--optimizer", type=str, default=None, choices=["adam", "sgd"])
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
        resume=not args.no_resume, save_outputs=not args.no_save)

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
