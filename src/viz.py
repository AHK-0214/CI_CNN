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
