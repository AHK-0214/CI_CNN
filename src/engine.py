"""
Shared training / evaluation helpers for the Face Recognition CNN project.

These functions are used by both Phase 2 (baseline CNN) and Phase 3 (improved CNN
+ hyperparameter tuning), so the training loop, checkpoint/resume logic, metric
computation and test-artifact generation live in one place.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config, data, viz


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


def make_optimizer(model, name=None, lr=None, weight_decay=None, momentum=0.9):
    """Create an Adam / AdamW / SGD optimizer (defaults come from the Phase 2 config)."""
    name = (config.PHASE2_OPTIMIZER if name is None else str(name)).lower()
    lr = config.PHASE2_LR if lr is None else float(lr)
    wd = config.PHASE2_WEIGHT_DECAY if weight_decay is None else float(weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=float(momentum),
                               weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name!r} (supported: 'adam', 'adamw', 'sgd')")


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
# Generic training loop with checkpointing / resume / early stopping
# ---------------------------------------------------------------------------
def _normalize_early_stopping(early_stopping):
    """Validate/normalise an early-stopping config (or return ``None``)."""
    if not early_stopping:
        return None
    monitor = str(early_stopping.get("monitor", "val_acc"))
    if monitor not in ("val_acc", "val_loss", "train_acc", "train_loss"):
        raise ValueError(f"Unknown early-stopping monitor {monitor!r}")
    default_mode = "max" if monitor.endswith("acc") else "min"
    mode = str(early_stopping.get("mode", default_mode)).lower()
    if mode not in ("max", "min"):
        raise ValueError(f"Unknown early-stopping mode {mode!r}")
    patience = int(early_stopping.get("patience", 10))
    if patience < 1:
        raise ValueError("Early-stopping patience must be >= 1")
    min_delta = float(early_stopping.get("min_delta", 0.0))
    if min_delta < 0:
        raise ValueError("Early-stopping min_delta must be >= 0")
    return {"monitor": monitor, "mode": mode,
            "min_delta": min_delta, "patience": patience}


def _es_improved(value, best, mode, min_delta):
    if best is None:
        return True
    if mode == "max":
        return value > best + min_delta
    return value < best - min_delta


def fit_model(model, train_loader, val_loader, criterion, optimizer, device, epochs, *,
              run_meta=None, resume_keys=(), resume=True, save_dir=None,
              early_stopping=None, log=print):
    """
    Train *model* for up to *epochs* epochs, evaluating on the validation split
    after every epoch.  The best state is chosen by highest validation accuracy
    (ties broken by lower validation loss) and restored into *model* before
    returning.

    Optional **early stopping** (standard Keras / PyTorch-Lightning style,
    see Prechelt 1998): pass ``early_stopping={"monitor": "val_acc",
    "min_delta": 0.003, "patience": 8}``.  Training stops early when the
    monitored metric does not improve by at least *min_delta* for *patience*
    consecutive epochs; the best checkpoint is still restored.  Early-stopped
    runs are marked in the checkpoint so resuming with ``resume=True`` does not
    retrain them.

    When *save_dir* is given, the following are written there:
      training_history.csv, best_model.pt, last_checkpoint.pt
    and an existing ``last_checkpoint.pt`` with matching *resume_keys* is resumed
    when ``resume=True``.

    Returns a dict with ``history`` (DataFrame), ``best_epoch``, ``best_val_acc``,
    ``best_val_loss``, ``epochs_completed``, ``epochs_this_run``,
    ``max_epochs``, ``early_stopping``, ``stopped_early`` and ``stopped_epoch``.
    """
    run_meta = dict(run_meta or {})
    save_dir = Path(save_dir) if save_dir is not None else None
    hist_csv = best_ckpt_path = last_ckpt_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        hist_csv = save_dir / "training_history.csv"
        best_ckpt_path = save_dir / "best_model.pt"
        last_ckpt_path = save_dir / "last_checkpoint.pt"

    es = _normalize_early_stopping(early_stopping)

    history_cols = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                    "epoch_time_sec"]
    history_rows = []
    start_epoch = 1
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), 0
    best_state = None
    es_best = None
    es_wait = 0
    stopped_early = False
    stopped_epoch = None
    saved_max_epochs = None
    resume_finished = False

    if resume and last_ckpt_path is not None and last_ckpt_path.exists():
        try:
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            saved_meta = ckpt.get("config", {})
            same_setup = all(saved_meta.get(k) == run_meta.get(k) for k in resume_keys)
            if same_setup:
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)
                history_rows = list(ckpt["history"])
                start_epoch = int(ckpt["epoch"]) + 1
                best_val_acc = float(ckpt["best_val_acc"])
                best_val_loss = float(ckpt["best_val_loss"])
                best_epoch = int(ckpt["best_epoch"])
                saved_max_epochs = ckpt.get("max_epochs")
                log(f"Resuming from {last_ckpt_path}: epoch {ckpt['epoch']} done, "
                    f"best val acc {best_val_acc * 100:.2f}% (epoch {best_epoch}).")
                # Rebuild early-stopping state from the saved history so resumed
                # runs keep the same patience counter even for older checkpoints.
                if es is not None and history_rows:
                    es_best, es_wait = None, 0
                    for row in history_rows:
                        value = float(row[es["monitor"]])
                        if _es_improved(value, es_best, es["mode"], es["min_delta"]):
                            es_best, es_wait = value, 0
                        else:
                            es_wait += 1
                    saved_es = _normalize_early_stopping(ckpt.get("early_stopping"))
                    saved_stopped = bool(ckpt.get("stopped_early", False))
                    saved_epoch = ckpt.get("stopped_epoch")
                    if (saved_stopped and saved_es == es
                            and (saved_max_epochs is None
                                 or int(epochs) <= int(saved_max_epochs))):
                        resume_finished = True
                        stopped_early = True
                        stopped_epoch = saved_epoch
                        es_wait = int(ckpt.get("es_wait", es_wait))
                    elif saved_stopped and saved_max_epochs is not None and int(epochs) > int(saved_max_epochs):
                        # User asked for a larger max epoch budget: allow the run
                        # to continue with a fresh patience counter.
                        stopped_early, stopped_epoch, es_wait = False, None, 0
            else:
                log("Existing checkpoint uses different configuration -> "
                    "training from scratch.")
                # drop stale files so an old best_model.pt is not restored later
                for stale in (last_ckpt_path, best_ckpt_path):
                    if stale is not None and stale.exists():
                        stale.unlink()
        except Exception as exc:  # corrupted / incompatible checkpoint
            log(f"Could not resume from {last_ckpt_path} ({exc}); "
                "training from scratch.")
            for stale in (last_ckpt_path, best_ckpt_path):
                if stale is not None and stale.exists():
                    stale.unlink()

    allowed_resume_epochs = start_epoch - 1
    skip_training = False
    if resume_finished:
        log(f"Previous run early-stopped at epoch {stopped_epoch}; restoring the "
            "best checkpoint without retraining.")
        skip_training = True
    elif epochs < allowed_resume_epochs:
        log(f"Requested epochs={epochs} < already trained epochs={allowed_resume_epochs}; "
            "skipping training and evaluating the existing best checkpoint.")
        skip_training = True
    elif start_epoch > epochs and history_rows:
        log(f"Already trained {allowed_resume_epochs} epochs (requested "
            f"{epochs}); skipping training and restoring the best checkpoint.")
        skip_training = True

    epochs_this_run = 0
    if not skip_training:
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device)
            val_stats = evaluate_loss_acc(model, val_loader, criterion, device)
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
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if best_ckpt_path is not None:
                    torch.save({
                        "model_state_dict": best_state,
                        "epoch": int(epoch),
                        "val_loss": float(val_loss),
                        "val_accuracy": float(val_acc),
                        "config": run_meta,
                    }, best_ckpt_path)

            if es is not None:
                metric_value = float(history_rows[-1][es["monitor"]])
                if _es_improved(metric_value, es_best, es["mode"], es["min_delta"]):
                    es_best, es_wait = metric_value, 0
                else:
                    es_wait += 1
                if es_wait >= es["patience"]:
                    stopped_early = True
                    stopped_epoch = int(epoch)

            if save_dir is not None:
                pd.DataFrame(history_rows, columns=history_cols).to_csv(hist_csv, index=False)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": int(epoch),
                    "max_epochs": int(epochs),
                    "best_epoch": int(best_epoch),
                    "best_val_acc": float(best_val_acc),
                    "best_val_loss": float(best_val_loss),
                    "history": history_rows,
                    "config": run_meta,
                    "early_stopping": es,
                    "stopped_early": bool(stopped_early),
                    "stopped_epoch": stopped_epoch,
                    "es_best": es_best,
                    "es_wait": int(es_wait),
                }, last_ckpt_path)

            mark = "  *best*" if improved else ""
            log(f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train loss {train_loss:.4f} acc {train_acc * 100:6.2f}% | "
                f"val loss {val_loss:.4f} acc {val_acc * 100:6.2f}% | "
                f"{dt:5.1f}s{mark}")

            if stopped_early:
                log(f"Early stopping at epoch {epoch:02d}: {es['monitor']} did not "
                    f"improve by >= {es['min_delta']:g} for {es['patience']} "
                    f"consecutive epochs (best epoch {best_epoch}).")
                break

    history = pd.DataFrame(history_rows, columns=history_cols)

    # ---- restore the best checkpoint ------------------------------------
    if best_ckpt_path is not None and best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        best_epoch = int(best_ckpt["epoch"])
        best_val_loss = float(best_ckpt["val_loss"])
        best_val_acc = float(best_ckpt["val_accuracy"])
    elif best_state is not None:
        model.load_state_dict(best_state)

    epochs_completed = int(history["epoch"].max()) if len(history) else 0
    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "epochs_completed": epochs_completed,
        "epochs_this_run": int(epochs_this_run),
        "max_epochs": int(epochs),
        "early_stopping": es,
        "stopped_early": bool(stopped_early),
        "stopped_epoch": stopped_epoch,
    }


# ---------------------------------------------------------------------------
# Test-set evaluation, figures and artifact saving (shared by Phases 2 & 3)
# ---------------------------------------------------------------------------
def evaluate_test_set(model, loader, criterion, device, class_names, paths=None):
    """
    Run the model on *loader* and compute all test metrics and tables.

    Returns a dict with ``test_loss``, ``test_acc``, ``metrics``, ``per_class``,
    ``top_confusions``, ``confusion_matrix``, ``confusion_matrix_normalized``,
    ``roc_data``, ``predictions`` (DataFrame when *paths* is given), ``y_true``,
    ``y_pred``, ``probs``, ``class_names`` and ``paths``.
    """
    class_names = list(class_names)
    n_classes = len(class_names)

    out = predict_loader(model, loader, device, criterion=criterion)
    y_true = out["y_true"]
    probs = out["probs"]
    y_pred = probs.argmax(axis=1).astype(int)
    test_loss = float(out["loss"])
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

    pred_df = None
    if paths is not None:
        pred_df = pd.DataFrame({
            "path": list(paths),
            "true_label": [class_names[int(i)] for i in y_true],
            "predicted_label": [class_names[int(i)] for i in y_pred],
            "confidence": np.round(probs.max(axis=1), 4),
            "correct": y_true == y_pred,
        })

    return {
        "test_loss": test_loss,
        "test_acc": test_acc,
        "metrics": metrics,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_norm,
        "roc_data": roc_data,
        "predictions": pred_df,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
        "class_names": class_names,
        "paths": list(paths) if paths is not None else None,
    }


def _prediction_items(paths, y_true, y_pred, probs, class_names, indices):
    items = []
    for idx in indices:
        idx = int(idx)
        items.append({
            "path": paths[idx],
            "true": class_names[int(y_true[idx])],
            "pred": class_names[int(y_pred[idx])],
            "confidence": float(probs[idx].max()),
            "correct": bool(y_true[idx] == y_pred[idx]),
        })
    return items


def _wrong_reference_items(paths, y_true, y_pred, probs, class_names,
                           indices, reference_root=None, reference_split=None):
    """Like :func:`_prediction_items` but also attaches a reference image of
    the *predicted* person for misclassified samples."""
    items = []
    for idx in indices:
        idx = int(idx)
        pred_cls = class_names[int(y_pred[idx])]
        ref = None
        if reference_root is not None:
            ref = data.class_reference_image(
                pred_cls, root=reference_root, split=reference_split)
        items.append({
            "path": paths[idx],
            "true": class_names[int(y_true[idx])],
            "pred": pred_cls,
            "confidence": float(probs[idx].max()),
            "correct": False,
            "reference_path": ref,
            "reference_label": pred_cls,
        })
    return items


def build_test_figures(eval_out, class_names, *, title_prefix="CNN",
                       test_title="Public Figures test", seed=None,
                       reference_root=None, reference_split=None):
    """Create the confusion-matrix, ROC and sample-prediction figures."""
    class_names = list(class_names)
    cm = eval_out["confusion_matrix"]
    roc_data = eval_out["roc_data"]
    y_true, y_pred, probs = eval_out["y_true"], eval_out["y_pred"], eval_out["probs"]
    paths = eval_out["paths"]

    figures = {}
    figures["confusion_matrix"] = viz.plot_confusion_matrix(
        cm, class_names,
        title=f"{title_prefix} - test confusion matrix (row-normalised)",
        normalize=True)
    figures["roc_curves"] = viz.plot_roc_curves(
        roc_data, title=f"{title_prefix} - test ROC curves (one-vs-rest)")

    if paths is not None:
        rng = np.random.default_rng(config.SEED if seed is None else seed)
        correct_idx = np.flatnonzero(y_true == y_pred)
        wrong_idx = np.flatnonzero(y_true != y_pred)

        if len(correct_idx):
            picks_c = rng.choice(correct_idx, size=min(8, len(correct_idx)),
                                 replace=False)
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
            _prediction_items(paths, y_true, y_pred, probs, class_names,
                              sample_picks),
            title=f"{test_title} - sample predictions "
                  "(green = correct, red = misclassified)")

        if len(wrong_idx):
            top_wrong = wrong_idx[np.argsort(-probs[wrong_idx].max(axis=1))][:12]
            figures["misclassified"] = viz.plot_predictions(
                _prediction_items(paths, y_true, y_pred, probs, class_names,
                                  top_wrong),
                title=f"{test_title} - most confident misclassifications")
            if reference_root is not None:
                top_wrong_ref = top_wrong[:8]
                figures["misclassified_reference"] = (
                    viz.plot_wrong_predictions_with_reference(
                        _wrong_reference_items(
                            paths, y_true, y_pred, probs, class_names,
                            top_wrong_ref, reference_root, reference_split),
                        title=(f"{test_title} - misclassified samples: true "
                               "person (left) vs predicted person example (right)")))

    return figures


def save_test_artifacts(out_dir, eval_out, figures):
    """Write the standard test-evaluation CSV/PNG artifacts into *out_dir*."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(eval_out["class_names"])

    eval_out["metrics"].to_csv(out_dir / "metrics.csv", index=False)
    eval_out["per_class"].to_csv(out_dir / "per_class_metrics.csv", index=False)
    eval_out["top_confusions"].to_csv(out_dir / "top_confusions.csv", index=False)
    pd.DataFrame(eval_out["confusion_matrix"], index=class_names,
                 columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    pd.DataFrame(eval_out["confusion_matrix_normalized"], index=class_names,
                 columns=class_names).to_csv(
        out_dir / "confusion_matrix_normalized.csv")
    if eval_out["predictions"] is not None:
        eval_out["predictions"].to_csv(out_dir / "test_predictions.csv", index=False)
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")


def evaluate_model_on_test(model, test_loader, criterion, device, class_names, *,
                           paths=None, seed=None, title_prefix="CNN",
                           test_title="Public Figures test", out_dir=None,
                           reference_root=None, reference_split=None):
    """
    Evaluate *model* on the test loader, build the test figures and optionally
    save all standard test artifacts into *out_dir*.

    When *reference_root* is given (the dataset folder with class sub-folders),
    a ``misclassified_reference`` figure is also built/saved that pairs each
    misclassified test image with an example photo of the predicted person.

    Returns ``(eval_out, figures)``.
    """
    eval_out = evaluate_test_set(model, test_loader, criterion, device,
                                 class_names, paths=paths)
    figures = build_test_figures(
        eval_out, class_names, title_prefix=title_prefix,
        test_title=test_title, seed=seed,
        reference_root=reference_root, reference_split=reference_split)
    if out_dir is not None:
        save_test_artifacts(out_dir, eval_out, figures)
    return eval_out, figures
