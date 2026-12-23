"""
Plotting helpers for the Face Recognition CNN project.

Every function returns a matplotlib ``Figure`` (and does not call ``plt.show()``),
so callers can either display it inline in a notebook or save it to ``outputs/``.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from . import config


def plot_counts_bar(labels, series: dict, title="", figsize=(16, 6)):
    """Grouped bar chart. ``series`` maps a series name to a list of values."""
    labels = list(labels)
    fig, ax = plt.subplots(figsize=figsize)
    n = max(len(series), 1)
    x = np.arange(len(labels))
    w = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x - 0.4 + w / 2 + i * w, list(vals), width=w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Number of images")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_class_samples(items_by_class, samples_per_class=4, classes_per_fig=10,
                       title="", seed=None):
    """
    Return a list of figures, each with one class per row and
    *samples_per_class* random images per row.
    """
    rng = random.Random(config.SEED if seed is None else seed)
    classes = list(items_by_class.keys())
    figs = []
    for start in range(0, len(classes), classes_per_fig):
        chunk = classes[start:start + classes_per_fig]
        n_rows, n_cols = len(chunk), samples_per_class
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.0, n_rows * 2.1))
        axes = np.atleast_2d(axes).reshape(n_rows, n_cols)
        for r, cls in enumerate(chunk):
            paths = items_by_class[cls]
            picks = rng.sample(paths, min(samples_per_class, len(paths)))
            for c in range(n_cols):
                ax = axes[r, c]
                ax.axis("off")
                if c < len(picks):
                    ax.imshow(Image.open(picks[c]).convert("RGB"))
                if c == 0:
                    ax.set_title(cls, fontsize=9, loc="left", fontweight="bold")
        fig.suptitle(f"{title}  (classes {start + 1}-{start + len(chunk)})",
                     fontsize=13, y=1.001)
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_batch(images, labels, class_names, title="", n=8):
    """Plot the first *n* images of a (normalised) batch coming from a DataLoader."""
    n = min(n, len(images))
    fig, axes = plt.subplots(1, n, figsize=(n * 1.7, 2.3))
    axes = np.atleast_1d(axes)
    for i in range(n):
        img = images[i].permute(1, 2, 0).numpy()
        img = np.clip(img * 0.5 + 0.5, 0, 1)   # de-normalise (mean/std = 0.5)
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(class_names[int(labels[i])], fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_loader_batch(loader, class_names, title="", n=8):
    """Convenience wrapper: grab one batch from *loader* and plot it."""
    images, labels = next(iter(loader))
    return plot_batch(images, labels, class_names, title=title, n=n)


# ---------------------------------------------------------------------------
# Phase 2+ plots: training curves, confusion matrix, ROC curves, predictions
# ---------------------------------------------------------------------------
def plot_training_curves(history, title="Baseline CNN - training curves"):
    """Plot train/validation loss and accuracy per epoch from *history* DataFrame."""
    epochs = history["epoch"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    ax = axes[0]
    ax.plot(epochs, history["train_loss"], marker="o", ms=4, lw=1.8, label="Train loss")
    ax.plot(epochs, history["val_loss"], marker="s", ms=4, lw=1.8, label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, history["train_acc"] * 100.0, marker="o", ms=4, lw=1.8,
            label="Train accuracy")
    ax.plot(epochs, history["val_acc"] * 100.0, marker="s", ms=4, lw=1.8,
            label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()

    if len(epochs) > 0:
        # best epoch = highest validation accuracy, ties broken by lower val loss
        best_i = int(np.lexsort((history["val_loss"].to_numpy(),
                                 -history["val_acc"].to_numpy()))[0])
        best_epoch = epochs[best_i]
        best_val_acc = float(history["val_acc"].iloc[best_i]) * 100.0
        for ax in axes:
            ax.axvline(best_epoch, color="gray", ls=":", lw=1.1, alpha=0.8)
        axes[1].annotate(
            f"best val acc: {best_val_acc:.2f}% (epoch {int(best_epoch)})",
            xy=(best_epoch, best_val_acc), xytext=(6, -16),
            textcoords="offset points", fontsize=8.5, color="#1a7f37")
        if len(epochs) <= 20:
            axes[0].set_xticks(epochs)
            axes[1].set_xticks(epochs)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


def plot_experiments_summary(summary,
                             title="Phase 3 - hyperparameter tuning (best validation accuracy)"):
    """
    Horizontal bar chart of best validation accuracy (%) per experiment.

    ``summary`` is the experiments-summary DataFrame with columns
    ``name``, ``best_val_acc`` and (optionally) ``best_val_loss``.  The best
    experiment (highest validation accuracy, ties broken by lower validation
    loss) is highlighted in green.
    """
    df = summary.reset_index(drop=True)
    if len(df) == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.set_title(title or "No experiments")
        return fig

    acc = df["best_val_acc"].to_numpy(dtype=float) * 100.0
    if "best_val_loss" in df.columns:
        best_i = int(np.lexsort((df["best_val_loss"].to_numpy(dtype=float),
                                 -df["best_val_acc"].to_numpy(dtype=float)))[0])
    else:
        best_i = int(np.argmax(acc))

    names = df["name"].astype(str).tolist()
    y = np.arange(len(df))
    colors = ["#2da44e" if i == best_i else "#4c78a8" for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(9.5, max(3.0, 0.55 * len(df) + 1.8)))
    bars = ax.barh(y, acc, color=colors, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Best validation accuracy (%)")
    ax.set_title(title, fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    xmax = max(1.0, float(acc.max())) * 1.18
    ax.set_xlim(0, xmax)
    for bar, val in zip(bars, acc):
        ax.text(bar.get_width() + xmax * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", fontsize=8.5)
    # reserve room for long experiment names on the left and the title on top
    max_len = max(len(n) for n in names)
    left = min(0.45, max(0.24, 0.011 * max_len + 0.08))
    fig.subplots_adjust(left=left, right=0.97, top=0.88, bottom=0.16)
    return fig


def plot_confusion_matrix(cm, class_names, title="Confusion matrix",
                          normalize=True, figsize=None):
    """
    Plot a confusion matrix.

    With ``normalize=True`` each row is divided by the number of true samples of
    that class, so the diagonal shows per-class recall.
    """
    cm = np.asarray(cm, dtype=float)
    n = len(class_names)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                         where=row_sums != 0)
        cbar_label = "Row-normalised (fraction of true class)"
    else:
        data = cm
        cbar_label = "Number of samples"

    if figsize is None:
        side = max(8.0, min(22.0, 0.42 * n + 4.0))
        figsize = (side + 1.5, side)

    fig, ax = plt.subplots(figsize=figsize)
    vmax = float(data.max()) if data.size and data.max() > 0 else 1.0
    im = ax.imshow(data, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(cbar_label)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    tick_fs = 6.5 if n > 20 else 8.0
    ax.set_xticklabels(class_names, rotation=90, fontsize=tick_fs)
    ax.set_yticklabels(class_names, fontsize=tick_fs)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=12)

    thresh = vmax * 0.55
    fmt = "{:.2f}" if normalize else "{:.0f}"
    cell_fs = 5.2 if n > 20 else 7.0
    for i in range(n):
        for j in range(n):
            val = data[i, j]
            if val > 0:
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        fontsize=cell_fs,
                        color="white" if val > thresh else "black")

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    fig.tight_layout()
    return fig


def plot_roc_curves(roc_data, title="ROC curves - test set (one-vs-rest)"):
    """
    Plot the macro-average, micro-average and faint per-class ROC curves.

    ``roc_data`` has the structure returned by ``phase2.compute_metrics``:
    ``{"macro": {fpr, tpr, auc}, "micro": {...}, "per_class": [{name, fpr, tpr, auc}, ...]}``.
    """
    fig, ax = plt.subplots(figsize=(8.5, 7.0))

    for cls_curve in roc_data.get("per_class", []):
        ax.plot(cls_curve["fpr"], cls_curve["tpr"], lw=0.6, alpha=0.18,
                color="tab:blue")

    micro = roc_data["micro"]
    macro = roc_data["macro"]
    ax.plot(micro["fpr"], micro["tpr"], lw=1.8, color="tab:green",
            label=f"Micro-average ROC (AUC = {micro['auc']:.3f})")
    ax.plot(macro["fpr"], macro["tpr"], lw=2.4, color="tab:red",
            label=f"Macro-average ROC (AUC = {macro['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="gray",
            label="Chance level (AUC = 0.5)")

    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_predictions(items, title="Sample predictions", n_cols=4, fontsize=9):
    """
    Plot test images with their true and predicted labels.

    ``items`` is a list of dicts with keys ``path``, ``true``, ``pred``,
    ``confidence`` and ``correct``. Correct predictions get a green title,
    misclassified ones a red title.
    """
    items = list(items)
    n = len(items)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.set_title(title or "No samples")
        return fig

    n_cols = max(1, min(n_cols, n))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.6, n_rows * 3.1))
    axes = np.atleast_1d(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    for ax, item in zip(axes, items):
        ax.imshow(Image.open(item["path"]).convert("RGB"))
        ax.axis("off")
        color = "#1a7f37" if item["correct"] else "#cf222e"
        ax.set_title(
            f"True: {item['true']}\nPred: {item['pred']} ({item['confidence']:.2f})",
            fontsize=fontsize, color=color, loc="center", pad=4)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig
