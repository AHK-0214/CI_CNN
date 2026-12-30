"""
Phase 4 — Model interpretation (10 points).

Analyses the **best saved Phase 3 model** (no retraining; weights are loaded
from ``outputs/phase3/best_model.pt``, i.e. ``E6_no_augmentation``) on Public
Figures test images:

* **Convolution filters** — extracts and plots weights from early, middle and
  late convolution layers plus per-layer filter statistics and L2-norm
  distributions.
* **Feature maps** — extracts activations at early / middle / late layers for
  a few test images and reports per-layer activation statistics (spatial size,
  channels, positivity, sparsity, channel selectivity).
* **Grad-CAM** — gradient-weighted class-activation maps for the predicted
  class on correctly classified and misclassified test images, with
  quantitative localisation statistics (central-face mass, peak position).
* **Occlusion sensitivity** — model-agnostic perturbation attribution
  (32x32 patches, stride 32) that measures how much the predicted-class
  probability drops when each region is hidden; it complements Grad-CAM and
  lets us measure agreement between the two attribution methods.  SHAP is not
  installed in the project environment, so occlusion sensitivity is used as
  the second, dependency-free attribution method.

Outputs are written to ``outputs/phase4/``::

    filters_<stage>_<block>.png      conv filter grids (early / middle / late)
    filter_norms.png                 per-layer filter L2-norm box plots
    filter_stats.csv                 per-layer filter weight statistics
    feature_maps_<stage>.png         feature-map channel grids for one image
    feature_maps_comparison.png      channel-mean maps across 4 images/layers
    feature_map_stats.csv            per-layer activation statistics
    selected_test_images.csv         test images used for interpretation
    gradcam_examples.png             input / Grad-CAM / overlay triptych
    gradcam_grid.png                 compact correct vs misclassified overlays
    gradcam_metrics.csv              per-image Grad-CAM localisation metrics
    gradcam_summary.csv              Grad-CAM metrics by correct/misclassified
    occlusion_examples.png           input / occlusion map / overlay triptych
    occlusion_metrics.csv            per-image occlusion metrics (+ agreement)
    occlusion_summary.csv            occlusion metrics by group
    attribution_summary.csv          combined correct / misclassified summary
    run_info.json                    source model, layers and settings
    summary.txt                      human-readable summary

Run as a script::

    python -m src.phase4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from . import config, data, viz
from .model import build_model, count_parameters
from .engine import get_device, set_seed


# ---------------------------------------------------------------------------
# Layer specifications
# ---------------------------------------------------------------------------
# The baseline and improved models share the same 4-block, 7-convolution
# backbone, but the improved model inserts a ``Dropout2d`` after each block when
# ``dropout > 0``.  The saved best Phase 3 model can be either variant (e.g.
# ``E2_no_dropout`` has *no* dropout layers), so hardcoding ``features.{i}``
# indices is fragile -- in the no-dropout variant those indices point at
# BatchNorm/MaxPool instead of convolutions.  The specs below therefore select
# the k-th convolution (0-based) and the ReLU that follows it, and the concrete
# module names are resolved from the loaded model by
# :func:`resolve_filter_layers` / :func:`resolve_feature_layers`.
#
#   0 = block 1 conv 1 (3 -> 32, stride 2)    4 = block 3 conv 1 (64 -> 128)
#   1 = block 1 conv 2 (32 -> 32)             5 = block 3 conv 2 (128 -> 128)
#   2 = block 2 conv 1 (32 -> 64)             6 = block 4 conv 1 (128 -> 256)
#   3 = block 2 conv 2 (64 -> 64)
FILTER_LAYERS = [
    {"stage": "early", "key": "early_block1_conv1", "conv": 0,
     "label": "Block 1 - Conv1 (3 -> 32, stride 2)"},
    {"stage": "early", "key": "early_block1_conv2", "conv": 1,
     "label": "Block 1 - Conv2 (32 -> 32)"},
    {"stage": "middle", "key": "middle_block2_conv1", "conv": 2,
     "label": "Block 2 - Conv1 (32 -> 64)"},
    {"stage": "middle", "key": "middle_block3_conv2", "conv": 5,
     "label": "Block 3 - Conv2 (128 -> 128)"},
    {"stage": "late", "key": "late_block4_conv1", "conv": 6,
     "label": "Block 4 - Conv1 (128 -> 256)"},
]

_FEATURE_META = {
    0: ("early_block1_conv1", "Block 1 Conv1 + ReLU"),
    1: ("early_block1_conv2", "Block 1 Conv2 + ReLU"),
    3: ("middle_block2_conv2", "Block 2 Conv2 + ReLU"),
    4: ("middle_block3_conv1", "Block 3 Conv1 + ReLU"),
    5: ("middle_block3_conv2", "Block 3 Conv2 + ReLU"),
    6: ("late_block4_conv1", "Block 4 Conv1 + ReLU"),
}
FEATURE_SPECS = [
    {"stage": stage, "conv": conv,
     "key": _FEATURE_META[conv][0], "label": _FEATURE_META[conv][1]}
    for stage, conv in (("early", 0), ("early", 1), ("middle", 3),
                        ("middle", 4), ("middle", 5), ("late", 6))
]
# Backwards-compatible alias; concrete module names are resolved at runtime.
FEATURE_LAYERS = FEATURE_SPECS
GRADCAM_CONV = 6  # last block conv + ReLU (14 x 14 x 256)


def _layer_names(model, kind: str) -> list:
    """``features.{i}`` names of every Conv2d ('conv') or ReLU ('relu') child."""
    names = []
    for name, module in model.features.named_children():
        if kind == "conv" and isinstance(module, nn.Conv2d):
            names.append(f"features.{name}")
        elif kind == "relu" and isinstance(module, nn.ReLU):
            names.append(f"features.{name}")
    return names


def resolve_filter_layers(model) -> list:
    """Filter specs with ``module`` resolved to this model's conv layer names."""
    convs = _layer_names(model, "conv")
    return [{**spec, "module": convs[spec["conv"]]} for spec in FILTER_LAYERS]


def resolve_feature_layers(model) -> list:
    """Feature specs with ``module`` resolved to this model's ReLU layer names."""
    relus = _layer_names(model, "relu")
    return [{**spec, "module": relus[spec["conv"]]} for spec in FEATURE_SPECS]


def resolve_gradcam_layer(model) -> str:
    """``features.{i}`` name of the last block's conv + ReLU for this model."""
    return _layer_names(model, "relu")[GRADCAM_CONV]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _jsonable(obj):
    """Recursively convert numpy / Path values to JSON-serialisable objects."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _resolve_phase3_dir(phase3_dir=None) -> Path:
    if phase3_dir is not None:
        path = Path(phase3_dir)
        if (path / "best_model.pt").exists() or (path / "experiments").is_dir():
            return path
        raise FileNotFoundError(
            f"Phase 3 output directory {path} does not contain best_model.pt "
            "or experiments/. Pass a valid saved Phase 3 snapshot.")
    from .artifacts import find_phase3_output_dir
    return find_phase3_output_dir()


def load_phase3_model(phase3_dir=None, device=None):
    """
    Rebuild the best saved Phase 3 ``ImprovedCNN`` and load its best weights.

    Returns ``(model, meta, class_names)``.  No training happens here.
    """
    dev = get_device(config.PHASE4_DEVICE if device is None else device)
    p3 = _resolve_phase3_dir(phase3_dir)

    info = {}
    info_path = p3 / "run_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    best_name = info.get("best_experiment")
    best_cfg = info.get("best_config")
    best_epoch = info.get("best_epoch")
    best_val_acc = info.get("best_val_acc")
    best_val_loss = info.get("best_val_loss")
    test_acc = info.get("test_acc")
    test_loss = info.get("test_loss")

    best_exp_path = p3 / "best_experiment.json"
    if best_exp_path.exists():
        best_exp = json.loads(best_exp_path.read_text(encoding="utf-8"))
        best_name = best_name or best_exp.get("best_experiment")
        best_cfg = best_cfg or best_exp.get("best_config")
        best_epoch = best_exp.get("best_epoch", best_epoch)
        best_val_acc = best_exp.get("best_val_acc", best_val_acc)
        best_val_loss = best_exp.get("best_val_loss", best_val_loss)

    ckpt_path = p3 / "best_model.pt"
    if not ckpt_path.exists() and best_name:
        ckpt_path = p3 / "experiments" / str(best_name) / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Saved Phase 3 model weights not found under {p3} "
            "(expected best_model.pt or experiments/<best>/best_model.pt).")

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    ckpt_cfg = ckpt.get("config", {}) or {}
    best_cfg = best_cfg or ckpt_cfg
    best_name = best_name or best_cfg.get("name")
    best_epoch = ckpt.get("epoch", best_epoch)
    if best_val_acc is None:
        best_val_acc = ckpt.get("val_accuracy")
    if best_val_loss is None:
        best_val_loss = ckpt.get("val_loss")

    classes = data.public_figures_classes()
    if not classes:
        raise FileNotFoundError(
            f"Public Figures dataset not found at {config.PUBLIC_FIGURES_DIR!r}; "
            "it is needed to map class indices to person names.")

    model_type = str(best_cfg.get("model", ckpt_cfg.get("model", "improved"))).lower()
    dropout = float(best_cfg.get("dropout", ckpt_cfg.get("dropout", 0.0)))
    num_classes = len(classes)
    model = build_model(model_type, num_classes=num_classes, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()

    meta = {
        "phase3_dir": str(p3),
        "checkpoint_path": str(ckpt_path),
        "model_class": type(model).__name__,
        "model_type": model_type,
        "best_experiment": best_name,
        "best_config": _jsonable(best_cfg),
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "best_val_acc": float(best_val_acc) if best_val_acc is not None else None,
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "test_acc": float(test_acc) if test_acc is not None else None,
        "test_loss": float(test_loss) if test_loss is not None else None,
        "trainable_params": int(count_parameters(model, trainable_only=True)),
        "num_classes": int(num_classes),
        "device": str(dev),
    }
    return model, meta, classes


def _eval_transform():
    """Clean evaluation transform (resize 224, ToTensor, Normalize mean=std=0.5)."""
    _, eval_tf = data.get_transforms(augment=False)
    return eval_tf


def _load_for_model(path, eval_tf, device):
    """Load one image -> (normalised tensor on device, 224x224 RGB array in [0, 1])."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Test image not found: {path}. Run from the repository root so the "
            "relative paths in outputs/phase3/test_predictions.csv resolve.")
    with Image.open(path) as im:
        img = im.convert("RGB")
        tensor = eval_tf(img).to(device)
        display = np.asarray(
            img.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.BILINEAR),
            dtype=np.float32) / 255.0
    return tensor, display


def select_test_images(phase3_dir, n_correct=None, n_wrong=None, seed=None) -> pd.DataFrame:
    """
    Deterministically choose test images from the saved Phase 3 predictions.

    ``n_correct`` correctly classified images are sampled from distinct classes
    (random class/image choice with the project seed); ``n_wrong`` misclassified
    images are the most confident errors.  Selection mirrors the Phase 2/3
    sample-prediction convention while keeping every selected image traceable.
    """
    n_correct = config.PHASE4_NUM_CORRECT if n_correct is None else int(n_correct)
    n_wrong = config.PHASE4_NUM_WRONG if n_wrong is None else int(n_wrong)
    seed = config.SEED if seed is None else int(seed)

    pred_path = Path(phase3_dir) / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Missing Phase 3 test predictions: {pred_path}. Phase 4 analyses "
            "the saved Phase 3 snapshot, so test_predictions.csv must be present.")
    df = pd.read_csv(pred_path).reset_index(drop=True)
    df["correct"] = df["correct"].astype(bool)
    if "confidence" not in df.columns:
        raise ValueError(f"{pred_path} has no 'confidence' column.")

    rng = np.random.default_rng(seed)

    correct_df = df[df["correct"]]
    picks = []
    classes = sorted(correct_df["true_label"].unique().tolist())
    rng.shuffle(classes)
    for cls in classes:
        if len(picks) >= n_correct:
            break
        sub = correct_df[correct_df["true_label"] == cls]
        pos = int(rng.integers(0, len(sub)))
        picks.append(int(sub.index[pos]))
    if len(picks) < n_correct:
        remaining = [int(i) for i in correct_df.index if int(i) not in picks]
        rng.shuffle(remaining)
        picks.extend(remaining[:n_correct - len(picks)])
    correct_sel = df.loc[picks].copy()
    correct_sel["test_index"] = picks
    correct_sel["role"] = "correct"

    wrong_df = (df[~df["correct"]]
                .sort_values("confidence", ascending=False)
                .head(n_wrong)
                .copy())
    wrong_df["test_index"] = wrong_df.index
    wrong_df["role"] = "misclassified"

    cols = ["test_index", "role", "path", "true_label", "predicted_label",
            "confidence", "correct"]
    out = pd.concat([correct_sel[cols], wrong_df[cols]], ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# Convolution filters
# ---------------------------------------------------------------------------
def compute_filter_stats(model) -> tuple[pd.DataFrame, dict]:
    """Per-layer weight statistics and per-filter L2 norms for conv layers."""
    rows = []
    norms = {}
    for spec in resolve_filter_layers(model):
        conv = model.get_submodule(spec["module"])
        w = conv.weight.detach().cpu().numpy().astype(float)
        flat = w.reshape(w.shape[0], -1)
        f_norms = np.linalg.norm(flat, axis=1)
        norms[spec["key"]] = f_norms
        rows.append({
            "stage": spec["stage"],
            "key": spec["key"],
            "layer": spec["label"],
            "module": spec["module"],
            "in_channels": int(w.shape[1]),
            "out_channels": int(w.shape[0]),
            "kernel_size": f"{w.shape[2]}x{w.shape[3]}",
            "n_filters": int(w.shape[0]),
            "weight_mean": float(w.mean()),
            "weight_std": float(w.std()),
            "weight_abs_mean": float(np.abs(w).mean()),
            "weight_min": float(w.min()),
            "weight_max": float(w.max()),
            "abs_lt_0.01_frac": float((np.abs(w) < 0.01).mean()),
            "mean_filter_l2": float(f_norms.mean()),
            "min_filter_l2": float(f_norms.min()),
            "max_filter_l2": float(f_norms.max()),
        })
    return pd.DataFrame(rows), norms


def build_filter_figures(model, filter_stats, filter_norms) -> dict:
    """Plot filter grids for every selected layer + filter-norm box plot."""
    figs = {}
    specs = resolve_filter_layers(model)
    for spec in specs:
        conv = model.get_submodule(spec["module"])
        w = conv.weight.detach().cpu().numpy().astype(float)
        n_show = min(config.PHASE4_FILTER_MAX_SHOW, w.shape[0])
        title = (
            f"{spec['stage'].capitalize()} filters - {spec['label']}\n"
            f"weights {w.shape[0]}x{w.shape[1]}x{w.shape[2]}x{w.shape[3]} "
            f"(showing {n_show}/{w.shape[0]} filters"
            + ("; RGB patches" if w.shape[1] == 3
               else "; mean over input channels") + ")"
        )
        figs[f"filters_{spec['key']}"] = viz.plot_filter_grid(
            w, title=title, max_filters=config.PHASE4_FILTER_MAX_SHOW)
    items = [(spec["key"], filter_norms[spec["key"]]) for spec in specs]
    figs["filter_norms"] = viz.plot_filter_norms(items)
    return figs


# ---------------------------------------------------------------------------
# Feature maps
# ---------------------------------------------------------------------------
def _extract_activations(model, image_tensor, modules):
    """Forward one image and return activations of the given module names."""
    acts = {}
    handles = []

    def _make_hook(name):
        def _hook(module, inputs, output):
            acts[name] = output.detach()
        return _hook

    for name in modules:
        handles.append(model.get_submodule(name).register_forward_hook(_make_hook(name)))
    try:
        with torch.no_grad():
            logits = model(image_tensor.unsqueeze(0))
    finally:
        for handle in handles:
            handle.remove()
    return acts, logits[0]


def _activation_stats(activation) -> dict:
    a = np.asarray(activation, dtype=float)
    if a.ndim == 4:
        a = a[0]
    c, h, w = a.shape
    sample_max = float(a.max()) if a.size else 0.0
    channel_means = a.mean(axis=(1, 2))
    return {
        "channels": int(c),
        "height": int(h),
        "width": int(w),
        "elements": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "frac_positive": float((a > 0).mean()),
        "near_zero_frac": (float((a < 0.01 * sample_max).mean())
                           if sample_max > 0 else 1.0),
        "channel_mean_std": float(channel_means.std()),
    }


def compute_feature_stats(model, selected_df, eval_tf, device) -> pd.DataFrame:
    """Average activation statistics per feature layer over the selected images."""
    specs = resolve_feature_layers(model)
    modules = [spec["module"] for spec in specs]
    per_layer = {m: [] for m in modules}
    for _, row in selected_df.iterrows():
        tensor, _ = _load_for_model(row["path"], eval_tf, device)
        acts, _ = _extract_activations(model, tensor, modules)
        for module in modules:
            per_layer[module].append(_activation_stats(acts[module].cpu().numpy()))

    rows = []
    for spec in specs:
        stats = pd.DataFrame(per_layer[spec["module"]])
        row = {
            "stage": spec["stage"],
            "key": spec["key"],
            "module": spec["module"],
            "layer": spec["label"],
        }
        for col in ["channels", "height", "width", "elements"]:
            row[col] = int(stats[col].iloc[0])
        for col in ["mean", "std", "p95", "max", "frac_positive",
                    "near_zero_frac", "channel_mean_std"]:
            row[col] = float(stats[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_feature_map_figures(model, selected_df, eval_tf, device) -> dict:
    """Feature-map channel grids for one image + cross-image/layer comparison."""
    figs = {}
    if selected_df.empty:
        return figs

    chosen = selected_df.iloc[0]
    tensor, _ = _load_for_model(chosen["path"], eval_tf, device)
    specs = resolve_feature_layers(model)
    modules = [spec["module"] for spec in specs]
    acts, _ = _extract_activations(model, tensor, modules)
    by_key = {spec["key"]: spec for spec in specs}
    example_layers = {
        "early": by_key["early_block1_conv1"],
        "middle": by_key["middle_block3_conv1"],
        "late": by_key["late_block4_conv1"],
    }
    for stage, spec in example_layers.items():
        module = spec["module"]
        activation = acts[module][0].cpu().numpy()
        fig_key = f"feature_maps_{stage}"
        figs[fig_key] = viz.plot_feature_maps(
            activation,
            title=(f"Feature maps ({stage}) - {spec['label']} "
                   f"({activation.shape[0]}x{activation.shape[1]}x{activation.shape[2]})\n"
                   f"image: true={chosen['true_label']}, "
                   f"pred={chosen['predicted_label']} ({chosen['confidence']:.2f})"),
            channels=config.PHASE4_FEATURE_CHANNELS)

    correct_rows = selected_df[selected_df["role"] == "correct"].head(2)
    wrong_rows = selected_df[selected_df["role"] == "misclassified"].head(2)
    comp_df = pd.concat([correct_rows, wrong_rows], ignore_index=True)
    layer_order = [by_key["early_block1_conv1"]["module"],
                   by_key["middle_block3_conv1"]["module"],
                   by_key["late_block4_conv1"]["module"]]
    layer_titles = [
        "Early\nblock 1 (112x112x32)",
        "Middle\nblock 3 (28x28x128)",
        "Late\nblock 4 (14x14x256)",
    ]
    images, maps, image_titles = [], [], []
    for _, row in comp_df.iterrows():
        tensor_i, display_i = _load_for_model(row["path"], eval_tf, device)
        acts_i, _ = _extract_activations(model, tensor_i, layer_order)
        images.append(display_i)
        maps.append([acts_i[m][0].cpu().numpy().mean(axis=0) for m in layer_order])
        image_titles.append(
            f"true: {row['true_label']}\npred: {row['predicted_label']} "
            f"({row['confidence']:.2f})")
    figs["feature_maps_comparison"] = viz.plot_feature_map_comparison(
        images, maps, layer_titles, image_titles,
        title="Channel-mean activation maps across early / middle / late layers")
    return figs


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def compute_gradcam(model, image_tensor, target_class, device,
                    target_module=None):
    """
    Grad-CAM for one image and one target class.

    Returns ``(cam, probs)`` where ``cam`` is a 2-D map in [0, 1] upsampled to
    the input size and ``probs`` is the full softmax vector.
    """
    if target_module is None:
        target_module = resolve_gradcam_layer(model)
    module = model.get_submodule(target_module)
    captured = {}

    def _hook(m, inputs, output):
        captured["act"] = output

    handle = module.register_forward_hook(_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image_tensor.unsqueeze(0).to(device))
        act = captured["act"]
        score = logits[0, int(target_class)]
        grads = torch.autograd.grad(score, act, retain_graph=False,
                                    create_graph=False)[0]
        act0 = act[0].detach()
        grads0 = grads[0]
        weights = grads0.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act0).sum(dim=0))
        cam_max = float(cam.max().item())
        if cam_max > 1e-12:
            cam = cam / cam_max
        cam_up = F.interpolate(cam[None, None],
                               size=image_tensor.shape[1:],
                               mode="bilinear", align_corners=False)[0, 0]
        up_max = float(cam_up.max().item())
        if up_max > 1e-12:
            cam_up = cam_up / up_max
        probs = torch.softmax(logits.detach(), dim=1)[0]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.eval()
    return cam_up.detach().cpu().numpy(), probs.detach().cpu().numpy()


def _peak_xy(map2d):
    arr = np.asarray(map2d, dtype=float)
    h, w = arr.shape
    idx = int(np.nanargmax(arr))
    y, x = divmod(idx, w)
    return (x + 0.5) / float(w), (y + 0.5) / float(h)


def _centroid_xy(map2d):
    arr = np.clip(np.asarray(map2d, dtype=float), 0.0, None)
    total = float(arr.sum())
    if total <= 1e-12:
        return float("nan"), float("nan")
    h, w = arr.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((arr * xs).sum() / total)
    cy = float((arr * ys).sum() / total)
    return (cx + 0.5) / float(w), (cy + 0.5) / float(h)


def _central_mass(map2d, frac=0.6):
    """Fraction of non-negative attribution mass inside the central ``frac`` box."""
    arr = np.clip(np.asarray(map2d, dtype=float), 0.0, None)
    total = float(arr.sum())
    if total <= 1e-12:
        return float("nan")
    h, w = arr.shape
    y0 = int(round(h * (1.0 - frac) / 2.0))
    y1 = int(round(h * (1.0 + frac) / 2.0))
    x0 = int(round(w * (1.0 - frac) / 2.0))
    x1 = int(round(w * (1.0 + frac) / 2.0))
    return float(arr[y0:y1, x0:x1].sum() / total)


def analyse_gradcam(model, selected_df, class_to_idx, eval_tf, device):
    """Run Grad-CAM on every selected image; return metrics, summary, cams."""
    rows = []
    samples = []
    cam_maps = {}
    for _, item in selected_df.iterrows():
        tensor, display = _load_for_model(item["path"], eval_tf, device)
        target_idx = int(class_to_idx[item["predicted_label"]])
        cam, probs = compute_gradcam(model, tensor, target_idx, device)
        peak_x, peak_y = _peak_xy(cam)
        cent_x, cent_y = _centroid_xy(cam)
        group = "correct" if bool(item["correct"]) else "misclassified"
        rows.append({
            "test_index": int(item["test_index"]),
            "role": item["role"],
            "path": item["path"],
            "true_label": item["true_label"],
            "predicted_label": item["predicted_label"],
            "confidence": float(item["confidence"]),
            "correct": bool(item["correct"]),
            "target_index": target_idx,
            "model_probability": float(probs[target_idx]),
            "cam_peak_x_norm": float(peak_x),
            "cam_peak_y_norm": float(peak_y),
            "cam_centroid_x_norm": float(cent_x),
            "cam_centroid_y_norm": float(cent_y),
            "cam_peak_radius": float(np.hypot(peak_x - 0.5, peak_y - 0.5)),
            "cam_central_mass_60": _central_mass(cam, frac=0.6),
        })
        cam_maps[int(item["test_index"])] = cam.astype(np.float32)
        samples.append({
            "image": display,
            "cam": cam,
            "title": (f"true: {item['true_label']}\n"
                      f"pred: {item['predicted_label']} ({item['confidence']:.2f})"),
            "group": group,
        })

    metrics = pd.DataFrame(rows)
    value_cols = ["confidence", "model_probability", "cam_peak_x_norm",
                  "cam_peak_y_norm", "cam_centroid_x_norm", "cam_centroid_y_norm",
                  "cam_peak_radius", "cam_central_mass_60"]
    summary = _summarize_by_group(metrics, value_cols)
    return metrics, summary, samples, cam_maps


# ---------------------------------------------------------------------------
# Occlusion sensitivity
# ---------------------------------------------------------------------------
def compute_occlusion_map(model, image_tensor, target_class, device, *,
                          patch=None, stride=None, baseline=0.0,
                          batch_size=16):
    """
    Patch-occlusion sensitivity for one image and target class.

    Slides a ``patch`` x ``patch`` square with ``stride`` over the 224x224
    input, replaces it with *baseline* (0 in normalised space = mid-grey), and
    records ``base_prob - occluded_prob`` for the target class.  Returns
    ``(grid, upsampled_map, base_prob)``; positive values mean the region
    supports the prediction.
    """
    patch = config.PHASE4_OCCLUSION_PATCH if patch is None else int(patch)
    stride = config.PHASE4_OCCLUSION_STRIDE if stride is None else int(stride)
    model.eval()
    x = image_tensor.to(device)
    h, w = int(x.shape[1]), int(x.shape[2])
    patch = min(patch, h, w)

    with torch.no_grad():
        base_probs = torch.softmax(model(x.unsqueeze(0)), dim=1)[0]
        base_prob = float(base_probs[int(target_class)].item())

    ys = list(range(0, max(h - patch, 0) + 1, stride))
    if not ys or ys[-1] + patch < h:
        ys.append(max(h - patch, 0))
    xs = list(range(0, max(w - patch, 0) + 1, stride))
    if not xs or xs[-1] + patch < w:
        xs.append(max(w - patch, 0))

    grid = np.zeros((len(ys), len(xs)), dtype=float)
    positions = [(i, j, y, x0)
                 for i, y in enumerate(ys) for j, x0 in enumerate(xs)]
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        batch = x.unsqueeze(0).repeat(len(chunk), 1, 1, 1)
        for k, (_, _, y, x0) in enumerate(chunk):
            batch[k, :, y:y + patch, x0:x0 + patch] = baseline
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1)[:, int(target_class)]
            probs = probs.detach().cpu().numpy()
        for k, (i, j, _, _) in enumerate(chunk):
            grid[i, j] = base_prob - float(probs[k])

    g = torch.from_numpy(grid).float()[None, None]
    up = F.interpolate(g, size=(h, w), mode="bilinear",
                       align_corners=False)[0, 0].numpy()
    return grid, up, base_prob


def _select_occlusion_subset(selected_df, max_samples):
    max_samples = int(max_samples)
    if max_samples <= 0 or selected_df.empty:
        return selected_df.iloc[0:0].copy()
    n_correct_target = max_samples // 2
    correct_rows = selected_df[selected_df["role"] == "correct"].head(n_correct_target)
    wrong_rows = selected_df[selected_df["role"] == "misclassified"].head(
        max_samples - len(correct_rows))
    if len(correct_rows) + len(wrong_rows) < max_samples:
        used = set(correct_rows["test_index"]).union(set(wrong_rows["test_index"]))
        extra = selected_df[~selected_df["test_index"].isin(used)].head(
            max_samples - len(correct_rows) - len(wrong_rows))
        return pd.concat([correct_rows, wrong_rows, extra], ignore_index=True)
    return pd.concat([correct_rows, wrong_rows], ignore_index=True)


def analyse_occlusion(model, occ_df, class_to_idx, eval_tf, device, cam_maps):
    """Run occlusion sensitivity on ``occ_df`` and compare with Grad-CAM maps."""
    rows = []
    samples = []
    for _, item in occ_df.iterrows():
        tensor, display = _load_for_model(item["path"], eval_tf, device)
        target_idx = int(class_to_idx[item["predicted_label"]])
        grid, up, base_prob = compute_occlusion_map(
            model, tensor, target_idx, device)
        peak_x, peak_y = _peak_xy(grid)
        positive = np.clip(grid, 0.0, None)
        max_drop = float(grid.max())

        cam = cam_maps.get(int(item["test_index"]))
        corr, iou = float("nan"), float("nan")
        if cam is not None and grid.size > 1:
            cam_grid = F.adaptive_avg_pool2d(
                torch.from_numpy(cam).float()[None, None],
                grid.shape)[0, 0].numpy()
            if cam_grid.std() > 1e-12 and grid.std() > 1e-12:
                corr = float(np.corrcoef(cam_grid.ravel(), grid.ravel())[0, 1])
            q_cam = float(np.quantile(cam_grid, 0.75))
            q_occ = float(np.quantile(grid, 0.75))
            mask_cam = cam_grid >= q_cam
            mask_occ = grid >= q_occ
            union = int(np.logical_or(mask_cam, mask_occ).sum())
            if union > 0:
                iou = float(np.logical_and(mask_cam, mask_occ).sum() / union)

        rows.append({
            "test_index": int(item["test_index"]),
            "role": item["role"],
            "path": item["path"],
            "true_label": item["true_label"],
            "predicted_label": item["predicted_label"],
            "confidence": float(item["confidence"]),
            "correct": bool(item["correct"]),
            "target_index": target_idx,
            "baseline_probability": float(base_prob),
            "mean_positive_drop": float(positive.mean()),
            "max_probability_drop": max_drop,
            "frac_positive_cells": float((grid > 0).mean()),
            "occlusion_peak_x_norm": float(peak_x),
            "occlusion_peak_y_norm": float(peak_y),
            "occlusion_central_pos_drop_share_60": _central_mass(up, frac=0.6),
            "gradcam_occlusion_pearson": corr,
            "gradcam_occlusion_top25_iou": iou,
        })
        samples.append({
            "image": display,
            "heatmap": up,
            "title": (f"true: {item['true_label']}\n"
                      f"pred: {item['predicted_label']} ({item['confidence']:.2f}) | "
                      f"max drop {max_drop:.2f}"),
            "group": "correct" if bool(item["correct"]) else "misclassified",
        })

    metrics = pd.DataFrame(rows)
    value_cols = ["confidence", "baseline_probability", "mean_positive_drop",
                  "max_probability_drop", "frac_positive_cells",
                  "occlusion_central_pos_drop_share_60",
                  "gradcam_occlusion_pearson", "gradcam_occlusion_top25_iou"]
    summary = _summarize_by_group(metrics, value_cols)
    return metrics, summary, samples


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def _summarize_by_group(metrics: pd.DataFrame, value_cols) -> pd.DataFrame:
    rows = []
    if metrics.empty:
        return pd.DataFrame(columns=["group", "n", *value_cols])
    correct = metrics[metrics["correct"].astype(bool)]
    wrong = metrics[~metrics["correct"].astype(bool)]
    for group, sub in (("correct", correct),
                       ("misclassified", wrong),
                       ("all", metrics)):
        row = {"group": group, "n": int(len(sub))}
        for col in value_cols:
            row[col] = float(sub[col].mean()) if len(sub) and col in sub else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_lookup(summary_df: pd.DataFrame, group: str, col: str) -> float:
    match = summary_df[summary_df["group"] == group]
    if not len(match) or col not in match.columns:
        return float("nan")
    return float(match.iloc[0][col])


def build_attribution_summary(gradcam_summary, occlusion_summary) -> pd.DataFrame:
    """Combine Grad-CAM and occlusion metrics for correct / misclassified / all."""
    rows = []
    specs = [
        ("Grad-CAM", "Mean confidence of predicted class",
         gradcam_summary, "confidence"),
        ("Grad-CAM", "Central-box (60%) CAM mass (chance = 0.36)",
         gradcam_summary, "cam_central_mass_60"),
        ("Grad-CAM", "Mean peak distance from image centre",
         gradcam_summary, "cam_peak_radius"),
        ("Occlusion", "Mean confidence of predicted class",
         occlusion_summary, "confidence"),
        ("Occlusion", "Central-box (60%) positive-drop share (chance = 0.36)",
         occlusion_summary, "occlusion_central_pos_drop_share_60"),
        ("Occlusion", "Mean max predicted-class probability drop",
         occlusion_summary, "max_probability_drop"),
        ("Grad-CAM vs Occlusion", "Top-25% attribution-mask IoU",
         occlusion_summary, "gradcam_occlusion_top25_iou"),
        ("Grad-CAM vs Occlusion", "Pearson correlation of attribution grids",
         occlusion_summary, "gradcam_occlusion_pearson"),
    ]
    for method, metric, src, col in specs:
        rows.append({
            "Method": method,
            "Metric": metric,
            "Correct (mean)": _summary_lookup(src, "correct", col),
            "Misclassified (mean)": _summary_lookup(src, "misclassified", col),
            "All (mean)": _summary_lookup(src, "all", col),
        })
    return pd.DataFrame(rows)


def _format_summary_text(meta, run_info, gradcam_summary, occlusion_summary,
                         attribution_summary, counts_line) -> str:
    def fmt(df, group, col, digits=3):
        val = _summary_lookup(df, group, col)
        return "n/a" if not np.isfinite(val) else f"{val:.{digits}f}"

    lines = [
        "Phase 4 - Model interpretation summary",
        f"Source model           : {meta['model_class']} "
        f"(best experiment: {meta.get('best_experiment')})",
        f"Checkpoint             : {meta['checkpoint_path']} "
        f"(epoch {meta.get('best_epoch')}, "
        f"val acc {(meta.get('best_val_acc') or float('nan')) * 100:.2f}%, "
        f"test acc {(meta.get('test_acc') or float('nan')) * 100:.2f}%)",
        f"Trainable parameters   : {meta['trainable_params']:,}",
        f"Device                 : {meta['device']}",
        f"Interpretation images  : {counts_line}",
        f"Filter layers          : {', '.join(s['key'] for s in run_info['filter_layers'])}",
        f"Feature layers         : {', '.join(s['module'] for s in run_info['feature_layers'])}",
        f"Grad-CAM target layer  : {run_info['gradcam_layer']} "
        "(last conv + ReLU, 14x14x256)",
        "Grad-CAM central mass (central 60% box, chance = 0.36): "
        f"correct {fmt(gradcam_summary, 'correct', 'cam_central_mass_60')} | "
        f"misclassified {fmt(gradcam_summary, 'misclassified', 'cam_central_mass_60')} | "
        f"all {fmt(gradcam_summary, 'all', 'cam_central_mass_60')}",
        "Occlusion central share (central 60% box, chance = 0.36): "
        f"correct {fmt(occlusion_summary, 'correct', 'occlusion_central_pos_drop_share_60')} | "
        f"misclassified {fmt(occlusion_summary, 'misclassified', 'occlusion_central_pos_drop_share_60')} | "
        f"all {fmt(occlusion_summary, 'all', 'occlusion_central_pos_drop_share_60')}",
        "Grad-CAM / occlusion agreement: "
        f"top-25% mask IoU {fmt(occlusion_summary, 'all', 'gradcam_occlusion_top25_iou')} | "
        f"Pearson r {fmt(occlusion_summary, 'all', 'gradcam_occlusion_pearson')}",
        f"Occlusion sensitivity  : {config.PHASE4_OCCLUSION_PATCH}x"
        f"{config.PHASE4_OCCLUSION_PATCH} patch, stride "
        f"{config.PHASE4_OCCLUSION_STRIDE} "
        f"({run_info.get('occlusion_grid', 'grid')}), baseline = 0 (grey)",
        f"Outputs                : {run_info.get('output_dir')}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 4 pipeline
# ---------------------------------------------------------------------------
def run_phase4(phase3_dir=None, device=None, seed=None, save_outputs=True,
               output_dir=None, max_correct=None, max_wrong=None,
               max_occlusion=None, log=print) -> dict:
    """
    Run Phase 4 model interpretation on the saved best Phase 3 model.

    Loads the saved Phase 3 best checkpoint (no retraining), extracts filter /
    feature-map visualisations, computes Grad-CAM and occlusion sensitivity on
    a deterministic selection of test images, and writes the artifacts to
    ``outputs/phase4/`` (or *output_dir*).
    """
    seed = config.SEED if seed is None else int(seed)
    max_correct = (config.PHASE4_NUM_CORRECT if max_correct is None
                   else int(max_correct))
    max_wrong = (config.PHASE4_NUM_WRONG if max_wrong is None
                 else int(max_wrong))
    max_occlusion = (config.PHASE4_NUM_OCCLUSION if max_occlusion is None
                     else int(max_occlusion))
    set_seed(seed)
    dev = get_device(config.PHASE4_DEVICE if device is None else device)
    out_dir = Path(config.PHASE4_OUTPUT_DIR if output_dir is None else output_dir)

    occ_side = len(range(0, config.IMG_SIZE - config.PHASE4_OCCLUSION_PATCH + 1,
                         config.PHASE4_OCCLUSION_STRIDE))
    occ_grid_desc = f"{occ_side}x{occ_side} grid"
    model, meta, classes = load_phase3_model(phase3_dir=phase3_dir, device=dev)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    log(f"Phase 4: loaded {meta['model_class']} ({meta.get('best_experiment')}) "
        f"from {meta['checkpoint_path']} on {dev}")
    if meta.get("test_acc") is not None:
        log(f"  saved test acc {meta['test_acc'] * 100:.2f}%, "
            f"val acc {(meta.get('best_val_acc') or float('nan')) * 100:.2f}%")

    selected = select_test_images(meta["phase3_dir"], max_correct, max_wrong, seed)
    eval_tf = _eval_transform()

    # Resolve the concrete conv/ReLU module names for this model variant (the
    # dropout setting shifts the features indices) and reuse them throughout.
    res_filter = resolve_filter_layers(model)
    res_feature = resolve_feature_layers(model)
    gradcam_layer = resolve_gradcam_layer(model)

    # ---- 1) convolution filters -----------------------------------------
    filter_stats, filter_norms = compute_filter_stats(model)
    figures = build_filter_figures(model, filter_stats, filter_norms)
    log(f"  filters: {len(res_filter)} conv layers, "
        f"{int(filter_stats['n_filters'].sum())} filters total")

    # ---- 2) feature maps -------------------------------------------------
    feature_stats = compute_feature_stats(model, selected, eval_tf, dev)
    figures.update(build_feature_map_figures(model, selected, eval_tf, dev))
    log("  feature-map statistics computed for "
        f"{len(selected)} images x {len(res_feature)} layers")

    # ---- 3) Grad-CAM -----------------------------------------------------
    gradcam_metrics, gradcam_summary, gradcam_samples, cam_maps = analyse_gradcam(
        model, selected, class_to_idx, eval_tf, dev)
    triptych_samples = (
        [s for s in gradcam_samples if s["group"] == "correct"][:2]
        + [s for s in gradcam_samples if s["group"] == "misclassified"][:2]
    )
    if triptych_samples:
        figures["gradcam_examples"] = viz.plot_gradcam_triptych(
            triptych_samples,
            title="Grad-CAM for the predicted class (Public Figures test)")
    group_order = [g for g in ("correct", "misclassified")
                   if any(s["group"] == g for s in gradcam_samples)]
    if gradcam_samples:
        figures["gradcam_grid"] = viz.plot_gradcam_grid(
            gradcam_samples, group_order,
            group_labels={"correct": "Correct", "misclassified": "Misclassified"},
            title="Grad-CAM overlays - correct vs misclassified test images")
    log(f"  Grad-CAM: {len(gradcam_metrics)} images "
        f"({int(gradcam_metrics['correct'].sum())} correct, "
        f"{int((~gradcam_metrics['correct']).sum())} misclassified)")

    # ---- 4) occlusion sensitivity ---------------------------------------
    occ_df = _select_occlusion_subset(selected, max_occlusion)
    occ_indices = set(int(i) for i in occ_df["test_index"])
    selected["use_occlusion"] = selected["test_index"].isin(occ_indices)
    occlusion_metrics, occlusion_summary, occlusion_samples = analyse_occlusion(
        model, occ_df, class_to_idx, eval_tf, dev, cam_maps)
    if occlusion_samples:
        figures["occlusion_examples"] = viz.plot_occlusion_triptych(
            occlusion_samples,
            title=(f"Occlusion sensitivity ({config.PHASE4_OCCLUSION_PATCH}x"
                   f"{config.PHASE4_OCCLUSION_PATCH} patch, stride "
                   f"{config.PHASE4_OCCLUSION_STRIDE}) - predicted-class "
                   "probability drop"))
    log(f"  occlusion sensitivity: {len(occlusion_metrics)} images "
        f"({occ_grid_desc})")

    attribution_summary = build_attribution_summary(
        gradcam_summary, occlusion_summary)

    counts_correct = int(selected["role"].eq("correct").sum())
    counts_wrong = int(selected["role"].eq("misclassified").sum())
    occ_correct = int(occlusion_metrics["correct"].sum()) if len(occlusion_metrics) else 0
    occ_wrong = (int((~occlusion_metrics["correct"].astype(bool)).sum())
                 if len(occlusion_metrics) else 0)
    counts_line = (
        f"{counts_correct} correct + {counts_wrong} misclassified "
        f"(gradient/feature analysis); {occ_correct} correct + {occ_wrong} "
        "misclassified (occlusion)"
    )

    run_info = {
        "phase": "Phase 4",
        "source_model": meta,
        "source_phase3_dir": meta["phase3_dir"],
        "seed": int(seed),
        "device": str(dev),
        "img_size": int(config.IMG_SIZE),
        "classes": list(classes),
        "selected_counts": {
            "correct": counts_correct,
            "misclassified": counts_wrong,
            "occlusion_correct": occ_correct,
            "occlusion_misclassified": occ_wrong,
        },
        "filter_layers": res_filter,
        "feature_layers": res_feature,
        "gradcam_layer": gradcam_layer,
        "gradcam_target": "predicted class",
        "occlusion_patch": int(config.PHASE4_OCCLUSION_PATCH),
        "occlusion_stride": int(config.PHASE4_OCCLUSION_STRIDE),
        "occlusion_baseline": 0.0,
        "occlusion_grid": occ_grid_desc,
        "central_box_fraction": 0.6,
        "central_box_chance": 0.36,
        "attribution_methods": ["Grad-CAM (predicted class)",
                                "Occlusion sensitivity (predicted-class probability drop)"],
        "shap_note": ("SHAP is not installed in the project environment; "
                      "occlusion sensitivity is used as the second, "
                      "model-agnostic attribution method."),
        "output_dir": str(out_dir),
    }
    summary_text = _format_summary_text(
        meta, run_info, gradcam_summary, occlusion_summary,
        attribution_summary, counts_line)

    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        filter_stats.to_csv(out_dir / "filter_stats.csv", index=False)
        feature_stats.to_csv(out_dir / "feature_map_stats.csv", index=False)
        selected.to_csv(out_dir / "selected_test_images.csv", index=False)
        gradcam_metrics.to_csv(out_dir / "gradcam_metrics.csv", index=False)
        gradcam_summary.to_csv(out_dir / "gradcam_summary.csv", index=False)
        occlusion_metrics.to_csv(out_dir / "occlusion_metrics.csv", index=False)
        occlusion_summary.to_csv(out_dir / "occlusion_summary.csv", index=False)
        attribution_summary.to_csv(out_dir / "attribution_summary.csv", index=False)
        (out_dir / "run_info.json").write_text(
            json.dumps(_jsonable(run_info), indent=2), encoding="utf-8")
        (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
        for key, fig in figures.items():
            fig.savefig(out_dir / f"{key}.png", dpi=150, bbox_inches="tight")

    return {
        "filter_stats": filter_stats,
        "filter_norms": filter_norms,
        "feature_stats": feature_stats,
        "selected": selected,
        "gradcam_metrics": gradcam_metrics,
        "gradcam_summary": gradcam_summary,
        "occlusion_metrics": occlusion_metrics,
        "occlusion_summary": occlusion_summary,
        "attribution_summary": attribution_summary,
        "figures": figures,
        "run_info": run_info,
        "source_meta": meta,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
        "loaded_from_snapshot": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 4 - Model interpretation (saved Phase 3 model)")
    parser.add_argument("--phase3-dir", type=str, default=None,
                        help="saved Phase 3 outputs directory "
                             "(default: outputs/phase3 or outputs/phase3_extended)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="where to write Phase 4 outputs (default: outputs/phase4)")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--correct", type=int, default=None,
                        help="number of correctly classified test images")
    parser.add_argument("--wrong", type=int, default=None,
                        help="number of misclassified test images")
    parser.add_argument("--occlusion-samples", type=int, default=None,
                        help="number of test images for occlusion sensitivity")
    parser.add_argument("--no-save", action="store_true",
                        help="do not write outputs/phase4")
    args = parser.parse_args(argv)

    res = run_phase4(
        phase3_dir=args.phase3_dir,
        device=args.device,
        output_dir=args.output_dir,
        max_correct=args.correct,
        max_wrong=args.wrong,
        max_occlusion=args.occlusion_samples,
        save_outputs=not args.no_save,
    )

    print()
    print(res["summary_text"])
    print()
    print("Filter statistics:")
    cols = ["stage", "key", "in_channels", "out_channels", "n_filters",
            "weight_mean", "weight_std", "weight_abs_mean", "mean_filter_l2"]
    print(res["filter_stats"][cols].round(4).to_string(index=False))
    print()
    print("Feature-map statistics:")
    cols = ["stage", "module", "channels", "height", "width", "frac_positive",
            "near_zero_frac", "channel_mean_std"]
    print(res["feature_stats"][cols].round(4).to_string(index=False))
    print()
    print("Attribution summary:")
    print(res["attribution_summary"].round(4).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
