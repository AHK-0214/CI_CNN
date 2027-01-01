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


def plot_wrong_predictions_with_reference(
        items, title="Misclassified samples - true person vs predicted person",
        pairs_per_row=2, fontsize=9):
    """
    For each misclassified sample, show the true test image (left) next to an
    example image of the *predicted* person (right).

    ``items`` is a list of dicts with keys ``path``, ``true``, ``pred``,
    ``confidence``, ``reference_path`` (optional) and ``reference_label``
    (optional, defaults to ``pred``).  Every pair is one misclassification.
    """
    items = list(items)
    n = len(items)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.set_title(title or "No misclassified samples")
        return fig

    pairs_per_row = max(1, int(pairs_per_row))
    pairs_per_row = min(pairs_per_row, n)
    n_cols = pairs_per_row * 2
    n_rows = int(np.ceil(n / pairs_per_row))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.3, n_rows * 2.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for k, item in enumerate(items):
        r, pair_col = divmod(k, pairs_per_row)
        c0 = pair_col * 2
        left = axes[r, c0]
        right = axes[r, c0 + 1]

        left.imshow(Image.open(item["path"]).convert("RGB"))
        left.axis("off")
        left.set_title(
            f"True: {item['true']}\nPred: {item['pred']} ({item['confidence']:.2f})",
            fontsize=fontsize, color="#cf222e", loc="center", pad=4)

        ref_path = item.get("reference_path")
        ref_label = item.get("reference_label", item["pred"])
        if ref_path and Path(ref_path).exists():
            right.imshow(Image.open(ref_path).convert("RGB"))
        else:
            right.text(0.5, 0.5, "no reference image", ha="center", va="center",
                       fontsize=fontsize, color="#57606a")
        right.axis("off")
        right.set_title(
            f"Predicted person example:\n{ref_label}",
            fontsize=fontsize, color="#cf222e", loc="center", pad=4)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Phase 4 plots: filters, feature maps, Grad-CAM, occlusion sensitivity
# ---------------------------------------------------------------------------
def _rescale01(arr):
    """Min-max rescale a 2-D array to [0, 1] (zeros when constant)."""
    arr = np.asarray(arr, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _heatmap_overlay(image, heat_norm, cmap="jet", alpha=0.45):
    """Blend a [0, 1] heatmap over an RGB image in [0, 1]."""
    image = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
    cm = plt.get_cmap(cmap)
    heat = cm(np.clip(np.asarray(heat_norm, dtype=float), 0.0, 1.0))[..., :3]
    return np.clip(image * (1.0 - alpha) + heat * alpha, 0.0, 1.0)


def plot_filter_grid(kernels, title="", max_filters=32, ncols=8):
    """
    Plot 3x3 convolution filters from a ``Conv2d`` weight tensor.

    ``kernels`` has shape ``(out_channels, in_channels, kh, kw)``.  When
    ``in_channels == 3`` (first layer) each filter is shown as an RGB patch;
    otherwise the kernel is averaged over its input channels and shown as a
    diverging heatmap.
    """
    kernels = np.asarray(kernels, dtype=float)
    n_out, n_in, kh, kw = kernels.shape
    n_show = max(1, min(int(max_filters), n_out))
    ncols = max(1, min(int(ncols), n_show))
    nrows = int(np.ceil(n_show / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.55 + 0.4,
                                                    nrows * 1.55 + 0.8))
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    if n_in == 3:
        for i in range(nrows * ncols):
            ax = axes.ravel()[i]
            ax.axis("off")
            if i >= n_show:
                continue
            rgb = np.transpose(kernels[i], (1, 2, 0))
            lo, hi = float(rgb.min()), float(rgb.max())
            rgb = (rgb - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(rgb)
            ax.imshow(rgb)
            ax.set_title(f"f{i}", fontsize=7, pad=1.5)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        return fig

    mean_kernels = kernels[:n_show].mean(axis=1)
    vmax = float(np.abs(mean_kernels).max())
    if vmax < 1e-12:
        vmax = 1.0
    im = None
    for i in range(nrows * ncols):
        ax = axes.ravel()[i]
        ax.axis("off")
        if i >= n_show:
            continue
        im = ax.imshow(mean_kernels[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"f{i}", fontsize=7, pad=1.5)
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02,
                     shrink=0.75, label="Mean kernel weight")
    fig.suptitle(title, fontsize=11)
    return fig


def plot_filter_norms(items, title="Filter L2 norms per convolution layer"):
    """Box plot of per-filter L2 norms. ``items`` is a list of ``(label, norms)``."""
    labels = [str(lbl) for lbl, _ in items]
    data = [np.asarray(vals, dtype=float) for _, vals in items]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.7 * len(items) + 2.0), 4.2))
    ax.boxplot(data, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#9ecae1", alpha=0.85))
    ax.set_xticks(np.arange(1, len(items) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Per-filter L2 norm (log scale)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_feature_maps(activation, title="", channels=16, ncols=4, cmap="viridis"):
    """Plot the first ``channels`` feature maps of a ``(C, H, W)`` activation."""
    activation = np.asarray(activation, dtype=float)
    c_total, height, width = activation.shape
    n_show = max(1, min(int(channels), c_total))
    ncols = max(1, min(int(ncols), n_show))
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 2.05, nrows * 2.05 + 0.6))
    axes = np.atleast_1d(axes).reshape(nrows, ncols)
    for i in range(nrows * ncols):
        ax = axes.ravel()[i]
        ax.axis("off")
        if i >= n_show:
            continue
        fmap = activation[i]
        vmax = float(fmap.max())
        ax.imshow(fmap, cmap=cmap, vmin=0.0, vmax=vmax if vmax > 0 else 1.0)
        ax.set_title(f"ch {i}  (max {vmax:.2f})", fontsize=7, pad=1.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_feature_map_comparison(images, layer_maps, layer_titles, image_titles,
                                title=""):
    """
    Grid comparing one spatial map per layer for several test images.

    ``images``: list of H x W x 3 RGB arrays in [0, 1].
    ``layer_maps``: list (per image) of lists (per layer) of 2-D maps.
    """
    images = list(images)
    n_rows = len(images)
    n_layers = len(layer_titles)
    n_cols = 1 + n_layers
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.5, n_rows * 2.35 + 0.5))
    axes = np.atleast_2d(axes).reshape(n_rows, n_cols)
    for r in range(n_rows):
        axes[r, 0].imshow(np.clip(images[r], 0.0, 1.0))
        axes[r, 0].set_ylabel(str(image_titles[r]), fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=10)
        for c in range(1, n_cols):
            fmap = np.asarray(layer_maps[r][c - 1], dtype=float)
            axes[r, c].imshow(fmap, cmap="viridis", vmin=0.0,
                              vmax=float(fmap.max()) if fmap.max() > 0 else 1.0)
        for c in range(n_cols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                label = "Input" if c == 0 else str(layer_titles[c - 1])
                axes[r, c].set_title(label, fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_gradcam_triptych(samples, title="", cmap="jet", alpha=0.45):
    """
    One row per sample with three columns: input, Grad-CAM heatmap, overlay.

    ``samples`` is a list of dicts with ``image`` (H x W x 3), ``cam`` (H x W
    normalised to [0, 1]) and ``title``.
    """
    samples = list(samples)
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(9.2, max(2.6, 2.65 * n + 0.5)))
    axes = np.atleast_2d(axes).reshape(n, 3)
    for r, item in enumerate(samples):
        image = np.clip(np.asarray(item["image"], dtype=float), 0.0, 1.0)
        cam = np.clip(np.asarray(item["cam"], dtype=float), 0.0, 1.0)
        overlay = _heatmap_overlay(image, cam, cmap=cmap, alpha=alpha)
        axes[r, 0].imshow(image)
        axes[r, 1].imshow(cam, cmap=cmap, vmin=0.0, vmax=1.0)
        axes[r, 2].imshow(overlay)
        axes[r, 0].set_ylabel(str(item.get("title", "")), fontsize=8,
                              rotation=0, ha="right", va="center", labelpad=10)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("Input")
            axes[r, 1].set_title("Grad-CAM")
            axes[r, 2].set_title("Overlay")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_gradcam_grid(samples, group_order, group_labels=None, title="",
                      cmap="jet", alpha=0.45):
    """Compact grid: one row per group (e.g. correct / misclassified), overlays only."""
    samples = list(samples)
    group_order = list(group_order)
    group_labels = dict(group_labels or {})
    by_group = {g: [s for s in samples if s.get("group") == g] for g in group_order}
    n_cols = max([1] + [len(v) for v in by_group.values()])
    n_rows = len(group_order)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.35 + 0.4, n_rows * 2.75 + 0.5))
    axes = np.atleast_2d(axes).reshape(n_rows, n_cols)
    for r, group in enumerate(group_order):
        items = by_group[group]
        for c in range(n_cols):
            ax = axes[r, c]
            if c >= len(items):
                ax.axis("off")
                continue
            item = items[c]
            overlay = _heatmap_overlay(item["image"], item["cam"],
                                       cmap=cmap, alpha=alpha)
            ax.imshow(overlay)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(str(item.get("title", "")), fontsize=7.2, pad=2)
        axes[r, 0].set_ylabel(str(group_labels.get(group, group)), fontsize=9,
                              rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_occlusion_triptych(samples, title="", cmap="magma", alpha=0.5):
    """
    One row per sample: input, occlusion-sensitivity map, overlay.

    ``samples`` is a list of dicts with ``image`` (H x W x 3), ``heatmap``
    (H x W predicted-class probability drop, positive = important) and ``title``.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    samples = list(samples)
    n = len(samples)
    vmax = max([1e-6] + [float(np.nanmax(np.asarray(s["heatmap"], dtype=float)))
                         for s in samples])
    fig, axes = plt.subplots(n, 3, figsize=(9.2, max(2.6, 2.65 * n + 0.5)))
    axes = np.atleast_2d(axes).reshape(n, 3)
    for r, item in enumerate(samples):
        image = np.clip(np.asarray(item["image"], dtype=float), 0.0, 1.0)
        drop = np.asarray(item["heatmap"], dtype=float)
        drop_vis = np.clip(drop, 0.0, vmax)
        overlay = _heatmap_overlay(image, drop_vis / vmax, cmap=cmap, alpha=alpha)
        axes[r, 0].imshow(image)
        axes[r, 1].imshow(drop_vis, cmap=cmap, vmin=0.0, vmax=vmax)
        axes[r, 2].imshow(overlay)
        axes[r, 0].set_ylabel(str(item.get("title", "")), fontsize=8,
                              rotation=0, ha="right", va="center", labelpad=10)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("Input")
            axes[r, 1].set_title("Occlusion sensitivity")
            axes[r, 2].set_title("Overlay")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax), cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02,
                 shrink=0.7, label="Predicted-class probability drop")
    return fig


# ---------------------------------------------------------------------------
# Phase 5 plots: face detection / cropping and transfer-learning comparison
# ---------------------------------------------------------------------------
def plot_face_detection_grid(samples, ncols=4, title=""):
    """
    Show MTCNN detection / cropping examples.

    Each sample is a dict with ``original`` (H x W x 3 uint8/float image),
    ``box`` ((x1, y1, x2, y2) in original pixels or ``None`` when no face was
    detected), ``cropped`` (H x W x 3 processed image) and ``title``.
    """
    from matplotlib.patches import Rectangle

    samples = list(samples)
    n = len(samples)
    ncols = max(1, min(int(ncols), max(n, 1)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows * 2, ncols,
                             figsize=(ncols * 2.3 + 0.4, nrows * 4.4 + 0.5))
    axes = np.atleast_2d(axes).reshape(nrows * 2, ncols)
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        top, bottom = axes[2 * r, c], axes[2 * r + 1, c]
        top.axis("off")
        bottom.axis("off")
        if i >= n:
            continue
        item = samples[i]
        image = np.clip(np.asarray(item["original"], dtype=float), 0.0, 255.0)
        if image.max() <= 1.0:
            image = image * 255.0
        top.imshow(image.astype(np.uint8))
        box = item.get("box")
        if box is not None:
            x1, y1, x2, y2 = [float(v) for v in box]
            top.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                    fill=False, edgecolor="lime", linewidth=1.6))
        top.set_title(str(item.get("title", "")), fontsize=7.5, pad=2)
        cropped = np.clip(np.asarray(item["cropped"], dtype=float), 0.0, 255.0)
        if cropped.max() <= 1.0:
            cropped = cropped * 255.0
        bottom.imshow(cropped.astype(np.uint8))
        if r == 0:
            top.set_title("Detected / original\n" + str(item.get("title", "")),
                          fontsize=7.2)
    axes[0, 0].set_ylabel("")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_margin_sweep(df, title="", figsize=(10.5, 5.0)):
    """
    Plot validation / test accuracy and test macro-F1 / macro-AUC against the
    MTCNN crop margin (negative = tighter than the detected face box).
    """
    data = df[df["margin"].notna()].sort_values("margin")
    x = data["margin"].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=figsize)
    series = [
        ("val_acc", "Validation accuracy", "o-"),
        ("test_acc", "Test accuracy", "s-"),
        ("test_f1_macro", "Test macro-F1", "^--"),
        ("test_auc_macro", "Test macro-AUC", "d--"),
    ]
    for col, label, style in series:
        if col in data.columns:
            ax.plot(x, data[col].astype(float).to_numpy(), style, label=label,
                    markersize=5, linewidth=1.5)
    ax.axvline(0.0, color="grey", linestyle=":", linewidth=1.0)
    ax.axvline(0.25, color="tab:green", linestyle=":", linewidth=1.0,
               label="default margin 0.25")
    ax.axhline(1.0 / 11.0, color="black", linestyle=":", linewidth=0.8,
               label="11-class chance (9.1%)")
    ax.set_xlabel("MTCNN crop margin (negative = tighter crop inside detected face box)")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig

def plot_margin_examples(rows, margins, title=""):
    """
    Grid of the same test images cropped with every margin in *margins*.

    ``rows`` is a list of dicts with ``title`` and ``images`` (a list of
    H x W x 3 arrays, one per margin).
    """
    rows = list(rows)
    margins = list(margins)
    nrows, ncols = len(rows), len(margins)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 1.55 + 0.5, nrows * 1.85 + 0.5))
    axes = np.atleast_2d(axes)
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if r >= len(rows) or c >= len(margins):
                continue
            image = np.clip(np.asarray(rows[r]["images"][c], dtype=float), 0, 255)
            if image.max() <= 1.0:
                image = image * 255.0
            ax.imshow(image.astype(np.uint8))
            if r == 0:
                ax.set_title(f"margin {margins[c]:+.2f}", fontsize=7.5, pad=2)
            if c == 0:
                ax.text(-0.08, 0.5, rows[r]["title"], transform=ax.transAxes,
                        ha="right", va="center", fontsize=7.0)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig

def plot_transfer_comparison(df, metrics, title="", figsize=(11, 4.6)):
    """
    Grouped bar chart comparing the transfer model on original vs processed data.

    ``df`` has one row per test set and columns including ``Set`` plus every name
    in *metrics* (values in [0, 1]); ``metrics`` is an ordered list of metric
    names to plot.
    """
    metrics = list(metrics)
    labels = df["Set"].astype(str).tolist()
    n_sets = max(len(labels), 1)
    x = np.arange(len(metrics))
    width = 0.8 / n_sets
    fig, ax = plt.subplots(figsize=figsize)
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [float(row.get(m, np.nan)) for m in metrics]
        ax.bar(x - 0.4 + width / 2 + i * width, vals, width=width,
               label=str(row["Set"]))
        for xi, v in zip(x - 0.4 + width / 2 + i * width, vals):
            if np.isfinite(v):
                ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# Bonus "Celebrity Twin" plots
# ---------------------------------------------------------------------------
def _twin_sorted(probabilities, top_k=None):
    """``{class: prob}`` (or pairs) -> ``[(class, prob), ...]`` sorted descending."""
    items = (list(probabilities.items()) if isinstance(probabilities, dict)
             else list(probabilities))
    items = sorted(((str(c), float(p)) for c, p in items),
                   key=lambda kv: kv[1], reverse=True)
    return items if top_k is None else items[:int(top_k)]


def plot_twin_ranking(probabilities, title="", top_k=3, figsize=(5.4, 2.3),
                      highlight=None, color="#4c72b0"):
    """
    Horizontal bar chart of the top-*top_k* class probabilities.

    *probabilities* is a ``{class_name: probability}`` mapping (or a list of
    ``(class_name, probability)`` pairs); *highlight* optionally colours one
    class differently (e.g. the true identity of a test image).
    """
    items = _twin_sorted(probabilities, top_k=top_k)
    items = items[::-1]                      # best on top
    labels = [c for c, _ in items]
    values = [p for _, p in items]
    colors = ["#dd8452" if (highlight is not None and c == highlight) else color
              for c in labels]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(np.arange(len(items)), values, color=colors, height=0.62)
    for yi, v in zip(np.arange(len(items)), values):
        ax.text(min(v + 0.01, max(values) * 1.04), yi, f"{v * 100:.1f}%",
                va="center", fontsize=8)
    ax.set_yticks(np.arange(len(items)))
    ax.set_yticklabels([c if len(c) <= 22 else c[:20] + "..." for c in labels],
                       fontsize=8)
    ax.set_xlim(0.0, max(0.5, max(values) * 1.22))
    ax.set_xlabel("softmax probability")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_twin_rankings_grid(rows, ncols=3, title="", top_k=3):
    """
    Grid of small top-*top_k* bar charts - one panel per uploaded photo.

    Each row is a dict with ``title``, ``probabilities`` and an optional
    ``highlight`` (class name drawn in a different colour).
    """
    rows = list(rows)
    n = len(rows)
    ncols = max(1, min(int(ncols), max(n, 1)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.4, nrows * 2.5))
    axes = np.atleast_2d(axes).reshape(nrows, ncols)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n:
            continue
        items = _twin_sorted(rows[i]["probabilities"], top_k=top_k)[::-1]
        labels = [c for c, _ in items]
        values = [p for _, p in items]
        highlight = rows[i].get("highlight")
        colors = ["#dd8452" if (highlight is not None and c == highlight) else "#4c72b0"
                  for c in labels]
        ax.barh(np.arange(len(items)), values, color=colors, height=0.62)
        for yi, v in zip(np.arange(len(items)), values):
            ax.text(v + max(values) * 0.02, yi, f"{v * 100:.1f}%",
                    va="center", fontsize=7.5)
        ax.set_yticks(np.arange(len(items)))
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlim(0.0, max(0.45, max(values) * 1.25))
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_title(str(rows[i].get("title", "")), fontsize=8)
        ax.grid(axis="x", alpha=0.25)
        ax.axis("on")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_twin_certificates(certificates, titles=None, ncols=2, title=""):
    """Grid of "Twin Certificate" cards (PIL images or numpy arrays)."""
    certificates = list(certificates)
    n = len(certificates)
    ncols = max(1, min(int(ncols), max(n, 1)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.6, nrows * 3.7))
    axes = np.atleast_2d(axes).reshape(nrows, ncols)
    titles = list(titles or [])
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(np.asarray(certificates[i]))
        if i < len(titles):
            ax.set_title(str(titles[i]), fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig
