"""
Phase 5 — Transfer Learning & Face Detection (30 points).

What this phase does (matching the assignment):

* Loads the **best saved Phase 3 model** (``ImprovedCNN``, ``E6_no_augmentation``,
  trained on the 50-class Public Figures dataset) as the **source model**.
* **Transfers** it to the 11-class Celebrity Faces dataset: the final classifier
  is replaced with a new 11-class head, all earlier layers are **frozen**, and
  only the new classifier is trained (the frozen backbone is used as a fixed
  feature extractor — a standard "linear probing" transfer-learning setup).
* Evaluates the transfer model on the **original** Celebrity Faces test split
  with the same metrics/plots as Phases 2/3.
* Then uses **MTCNN face detection** (``facenet-pytorch``,
  ``thresholds=[0.6, 0.7, 0.7]``) to locate and crop the main face in every
  Celebrity Faces image, saves the processed dataset with the same class/folder
  structure, and **re-evaluates the same transfer model** on the processed test
  images using the identical split (same class folders and file names).
* Compares original vs processed test results and reports whether face detection
  preprocessing helped, plus a discussion of whether applying face detection
  before the Phase 1/2 training could improve the earlier phases.

All training/evaluation/plotting logic is reused from :mod:`src.engine`,
:mod:`src.model`, :mod:`src.data` and :mod:`src.viz`.

Outputs are written to ``outputs/phase5/``::

    face_detection.csv / face_detection_summary.csv   per-image / per-class MTCNN results
    face_detection_grid.png                           sample detection/crop pairs
    transfer_head/                                    new classifier training artifacts
        training_history.csv / training_curves.png / best_model.pt / last_checkpoint.pt
    transfer_model.pt                                  full source backbone + trained 11-class head
    architecture.txt                                   transfer model layer/parameter table
    original/                                          evaluation on the original test set
        metrics.csv, per_class_metrics.csv, top_confusions.csv,
        confusion_matrix.csv (+ normalized), confusion_matrix.png,
        roc_curves.png, sample_predictions.png, misclassified.png, test_predictions.csv
    processed/                                         evaluation on the MTCNN-processed test set
        (same artifact set as original/)
    comparison_original_vs_processed.csv / comparison.png
    margin_experiment/                                MTCNN crop-margin follow-up
        framing_stats.csv / margin_sweep.csv / margin_sweep.png / margin_examples.png
    run_info.json / summary.txt

Run as a script::

    python -m src.phase5

Face detection needs ``facenet-pytorch`` (``pip install facenet-pytorch``); the
model itself needs the trained Phase 3 snapshot.  Pass ``--skip-detection`` to
reuse an existing processed dataset, ``--no-resume`` to retrain the head from
scratch and ``--force-detection`` to regenerate the face crops.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

from . import config, data, viz
from .artifacts import find_phase3_output_dir
from .engine import (compute_metrics, evaluate_model_on_test, fit_model, get_device,
                     make_optimizer, predict_loader, set_seed)
from .model import ImprovedCNN, count_parameters, model_summary_text


# Metrics compared between the original and processed test sets.
COMPARISON_METRICS = [
    "Accuracy",
    "Precision (macro)",
    "Recall (macro)",
    "F1-score (macro)",
    "AUC (macro, one-vs-rest)",
    "Top-5 accuracy",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _jsonable(obj):
    """Recursively convert numpy / Path / scalar values to JSON-friendly types."""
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
    return find_phase3_output_dir()


def _metrics_dict(metrics_df) -> dict:
    """``metrics.csv`` DataFrame -> ``{metric_name: value}``."""
    return {str(k): float(v) for k, v in zip(metrics_df["Metric"], metrics_df["Value"])}


def map_split_to_dir(split: dict, root) -> dict:
    """
    Rebuild a split dict whose ``X_*`` paths point into *root* while keeping the
    exact same files, labels and split assignment.

    Used for the MTCNN-processed dataset, which keeps the original class folder
    names and file names, so the split is identical by construction.
    """
    root = Path(root)
    out = dict(split)
    for name in ("train", "val", "test"):
        x_key, y_key = f"X_{name}", f"y_{name}"
        new_paths = []
        for path, label in zip(split[x_key], split[y_key]):
            cls = split["idx_to_class"][int(label)]
            candidate = root / cls / Path(path).name
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Processed image missing for split '{name}': {candidate}. "
                    "Run face detection first (remove --skip-detection).")
            new_paths.append(str(candidate))
        out[x_key] = new_paths
    return out


# ---------------------------------------------------------------------------
# Source model loading (Phase 3 best checkpoint)
# ---------------------------------------------------------------------------
def load_source_model(phase3_dir=None, device=None):
    """
    Rebuild the best saved Phase 3 ``ImprovedCNN`` and load its weights.

    Returns ``(model, meta)``.  No training happens here and no Public Figures
    files are needed: the number of classes and the dropout rate are read from
    the checkpoint itself.
    """
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    p3 = _resolve_phase3_dir(phase3_dir)

    ckpt_path = p3 / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Saved Phase 3 model weights not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    state = ckpt["model_state_dict"]
    ckpt_cfg = ckpt.get("config", {}) or {}

    lin_keys = [k for k in state
                if k.startswith("classifier.") and k.endswith(".weight")]
    if not lin_keys:
        raise ValueError(f"No classifier weights found in {ckpt_path}")
    num_classes = int(state[lin_keys[0]].shape[0])
    dropout = float(ckpt_cfg.get("dropout", 0.0))

    model = ImprovedCNN(num_classes=num_classes, dropout=dropout)
    model.load_state_dict(state)
    model.to(dev)
    model.eval()

    meta = {
        "phase3_dir": str(p3),
        "checkpoint_path": str(ckpt_path),
        "model_class": type(model).__name__,
        "num_classes": num_classes,
        "dropout": dropout,
        "best_experiment": ckpt_cfg.get("name"),
        "best_epoch": int(ckpt.get("epoch", 0)),
        "best_val_acc": float(ckpt.get("val_accuracy", float("nan"))),
        "best_val_loss": float(ckpt.get("val_loss", float("nan"))),
        "trainable_params": int(count_parameters(model, trainable_only=True)),
        "device": str(dev),
    }
    return model, meta


# ---------------------------------------------------------------------------
# MTCNN face detection / cropping
# ---------------------------------------------------------------------------
def build_mtcnn(device=None, thresholds=None, keep_all=None):
    """
    Create a ``facenet_pytorch.MTCNN`` detector.

    ``facenet-pytorch`` 2.6 calls ``torch.load`` without ``weights_only``.  With
    PyTorch >= 2.6 that defaults to ``True`` and raises for the shipped MTCNN
    checkpoints, so the call is temporarily patched here (the MTCNN weights are
    a trusted, package-provided file).
    """
    thresholds = (config.PHASE5_MTCNN_THRESHOLDS if thresholds is None
                  else tuple(thresholds))
    keep_all = (config.PHASE5_MTCNN_KEEP_ALL if keep_all is None
                else bool(keep_all))
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    try:
        import facenet_pytorch
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "facenet-pytorch is required for Phase 5 face detection. "
            "Install it with `pip install facenet-pytorch`."
        ) from exc

    original_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        mtcnn = facenet_pytorch.MTCNN(
            keep_all=keep_all, thresholds=list(thresholds), device=str(dev))
    finally:
        torch.load = original_load
    return mtcnn


def _select_main_face(boxes, probs):
    """Pick the main face: largest box area, ties broken by detector probability."""
    if boxes is None or len(boxes) == 0:
        return None, None
    boxes = np.asarray(boxes, dtype=float)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    scores = areas.copy()
    if probs is not None:
        scores = scores * np.asarray(probs, dtype=float)
    index = int(np.argmax(scores))
    prob = float(probs[index]) if probs is not None else None
    return boxes[index], prob


def _crop_with_margin(img, box, margin=None):
    """Crop *box* from *img* with a relative margin and resize to ``IMG_SIZE``."""
    margin = config.PHASE5_FACE_MARGIN if margin is None else float(margin)
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    mx, my = w * margin, h * margin
    x1, y1 = max(0.0, x1 - mx), max(0.0, y1 - my)
    x2, y2 = min(float(img.width), x2 + mx), min(float(img.height), y2 + my)
    crop = img.crop((int(round(x1)), int(round(y1)),
                     int(round(x2)), int(round(y2))))
    return crop.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.BILINEAR)


def prepare_face_dataset(src_dir=None, dst_dir=None, mtcnn=None, device=None,
                         margin=None, save_csv=None, log=print,
                         max_images_per_class=None) -> pd.DataFrame:
    """
    Detect/crop the main face in every Celebrity Faces image and save the
    processed images preserving the original class/folder/file names.

    Images where the detector finds no face fall back to the resized original
    image and are marked ``detected = False`` so the processed dataset keeps the
    same number of images (and therefore the identical split).  Returns a
    per-image DataFrame with the detection details.
    """
    src_dir = Path(config.CELEBRITY_FACES_DIR if src_dir is None else src_dir)
    dst_dir = Path(config.PHASE5_FACE_DIR if dst_dir is None else dst_dir)
    if mtcnn is None:
        mtcnn = build_mtcnn(device=device)

    classes = data.celebrity_faces_classes(src_dir)
    if not classes:
        raise FileNotFoundError(
            f"Celebrity Faces dataset not found at {src_dir!r}. "
            "Run the dataset cell of notebooks/project_colab.ipynb first.")

    rows = []
    n_total = 0
    for cls in classes:
        (dst_dir / cls).mkdir(parents=True, exist_ok=True)
        images = data.list_images(src_dir / cls)
        if max_images_per_class is not None:
            images = images[:int(max_images_per_class)]
        for src_path in images:
            n_total += 1
            with Image.open(src_path) as im:
                img = im.convert("RGB")
                boxes, probs = mtcnn.detect(img)
                box, prob = _select_main_face(boxes, probs)
                detected = box is not None
                if detected:
                    processed = _crop_with_margin(img, box, margin=margin)
                else:
                    processed = img.resize(
                        (config.IMG_SIZE, config.IMG_SIZE),
                        Image.Resampling.BILINEAR)
                out_path = dst_dir / cls / Path(src_path).name
                processed.save(out_path, quality=95)

            rows.append({
                "class": cls,
                "source_path": str(src_path),
                "processed_path": str(out_path),
                "detected": bool(detected),
                "n_faces": int(0 if boxes is None else len(boxes)),
                "selected_prob": float(prob) if prob is not None else float("nan"),
                "box_x1": float(box[0]) if detected else float("nan"),
                "box_y1": float(box[1]) if detected else float("nan"),
                "box_x2": float(box[2]) if detected else float("nan"),
                "box_y2": float(box[3]) if detected else float("nan"),
            })
        log(f"  face detection: {cls} done "
            f"({sum(1 for r in rows if r['class'] == cls)} images)")

    df = pd.DataFrame(rows)
    if save_csv is not None:
        Path(save_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)
    log(f"  face detection finished: {n_total} images, "
        f"{int(df['detected'].sum())} with a detected face "
        f"({df['detected'].mean() * 100:.1f}%), "
        f"{int((~df['detected']).sum())} fallback")
    return df


def summarize_face_detection(detection_df: pd.DataFrame) -> pd.DataFrame:
    """Per-class detection coverage / multi-face statistics."""
    rows = []
    for cls, sub in detection_df.groupby("class", sort=True):
        rows.append({
            "Class": cls,
            "Images": int(len(sub)),
            "Detected": int(sub["detected"].sum()),
            "No face": int((~sub["detected"]).sum()),
            "Detection rate": float(sub["detected"].mean()),
            "Mean faces per image": float(sub["n_faces"].mean()),
            "Multi-face images": int((sub["n_faces"] > 1).sum()),
            "Mean selected probability": float(sub["selected_prob"].mean()),
        })
    total = {
        "Class": "-- TOTAL --",
        "Images": int(len(detection_df)),
        "Detected": int(detection_df["detected"].sum()),
        "No face": int((~detection_df["detected"]).sum()),
        "Detection rate": float(detection_df["detected"].mean()),
        "Mean faces per image": float(detection_df["n_faces"].mean()),
        "Multi-face images": int((detection_df["n_faces"] > 1).sum()),
        "Mean selected probability": float(detection_df["selected_prob"].mean()),
    }
    return pd.DataFrame(rows + [total])


def build_detection_figure(detection_df: pd.DataFrame, n=None, seed=None):
    """Sample original/cropped pairs (with the detected box) for the figure."""
    n = config.PHASE5_DETECTION_GRID if n is None else int(n)
    seed = config.SEED if seed is None else int(seed)
    if detection_df.empty or n <= 0:
        return None
    rng = np.random.default_rng(seed)
    # Prefer showing successes and, when available, at least one fallback.
    successes = detection_df[detection_df["detected"]]
    failures = detection_df[~detection_df["detected"]]
    picks = []
    if len(successes):
        idx = rng.choice(successes.index.to_numpy(),
                         size=min(n - (1 if len(failures) else 0), len(successes)),
                         replace=False)
        picks.extend(int(i) for i in idx)
    if len(failures):
        picks.append(int(failures.index[0]))
    picks = picks[:n]
    samples = []
    for i in picks:
        row = detection_df.loc[i]
        with Image.open(row["source_path"]) as im:
            original = im.convert("RGB")
            original_arr = np.asarray(original, dtype=np.uint8)
        with Image.open(row["processed_path"]) as im:
            cropped = np.asarray(im.convert("RGB"), dtype=np.uint8)
        box = None
        if bool(row["detected"]):
            box = (row["box_x1"], row["box_y1"], row["box_x2"], row["box_y2"])
        samples.append({
            "original": original_arr,
            "cropped": cropped,
            "box": box,
            "title": (f"{row['class']}\n"
                      f"{'face' if bool(row['detected']) else 'no face (fallback)'}"
                      f" | faces={int(row['n_faces'])}"),
        })
    return viz.plot_face_detection_grid(
        samples, ncols=min(4, len(samples)),
        title="MTCNN face detection and cropping (Celebrity Faces)")


# ---------------------------------------------------------------------------
# Frozen-backbone feature extraction + new classifier head
# ---------------------------------------------------------------------------
def _feature_model(model):
    """A callable computing GAP features from the frozen convolutional backbone."""
    def _features(images):
        x = model.features(images)
        x = model.gap(x)
        return torch.flatten(x, start_dim=1)
    return _features


@torch.no_grad()
def extract_features(model, loader, device):
    """Return ``(features, labels)`` for every batch of *loader* using the backbone."""
    model.eval()
    features_fn = _feature_model(model)
    feats, labels = [], []
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        feats.append(features_fn(images).detach().cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(feats), np.concatenate(labels).astype(int)


def build_classifier_head(num_classes, in_features=256, dropout=None):
    """New classifier head: optional dropout + linear layer (matches ImprovedCNN)."""
    dropout = config.PHASE5_HEAD_DROPOUT if dropout is None else float(dropout)
    layers: list = []
    if dropout > 0.0:
        layers.append(nn.Dropout(p=dropout))
    layers.append(nn.Linear(in_features, int(num_classes)))
    return nn.Sequential(*layers)


def build_transfer_model(source_model, head, num_classes, dropout=None, device=None):
    """
    Full transfer model: the source backbone (frozen) + the trained 11-class head.

    The backbone is rebuilt with the **source** dropout setting so its
    ``features`` state dict matches exactly -- the head's own dropout is a
    separate concern, and the saved best model may have no dropout layers at
    all (e.g. ``E2_no_dropout``), which shifts the ``features`` module indices.
    The trained head (with its own dropout) is attached directly.
    """
    source_dropout = float(getattr(source_model, "dropout", 0.0))
    model = ImprovedCNN(num_classes=int(num_classes), dropout=source_dropout)
    model.features.load_state_dict(source_model.features.state_dict())
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier = head
    model.num_classes = int(num_classes)
    dev = get_device(device)
    model.to(dev)
    model.eval()
    return model


def train_classifier_head(source_model, split, device, *, epochs=None,
                          batch_size=None, optimizer=None, lr=None,
                          weight_decay=None, dropout=None, early_stopping=None,
                          resume=True, save_dir=None, seed=None, log=print):
    """
    Train the new 11-class head on features from the frozen source backbone.

    Features for the train/val splits are extracted once (the backbone never
    changes), then :func:`src.engine.fit_model` trains the small head with the
    same checkpointing / early-stopping logic used by Phases 2/3.
    """
    epochs = config.PHASE5_EPOCHS if epochs is None else int(epochs)
    batch_size = config.PHASE5_BATCH_SIZE if batch_size is None else int(batch_size)
    optimizer = config.PHASE5_OPTIMIZER if optimizer is None else str(optimizer)
    lr = config.PHASE5_LR if lr is None else float(lr)
    weight_decay = (config.PHASE5_WEIGHT_DECAY if weight_decay is None
                    else float(weight_decay))
    dropout = config.PHASE5_HEAD_DROPOUT if dropout is None else float(dropout)
    seed = config.SEED if seed is None else int(seed)
    if early_stopping is None:
        early_stopping = dict(config.PHASE5_EARLY_STOPPING)

    set_seed(seed)
    train_loader, val_loader, _ = data.build_loaders(
        split, batch_size=batch_size, augment=False)
    t0 = time.time()
    feats_train, y_train = extract_features(source_model, train_loader, device)
    feats_val, y_val = extract_features(source_model, val_loader, device)
    log(f"  extracted frozen-backbone features in {time.time() - t0:.1f}s: "
        f"train {feats_train.shape}, val {feats_val.shape}")

    train_ds = TensorDataset(torch.from_numpy(feats_train).float(),
                             torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(feats_val).float(),
                           torch.from_numpy(y_val).long())
    train_loader_f = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader_f = DataLoader(val_ds, batch_size=256, shuffle=False)

    head = build_classifier_head(len(split["classes"]),
                                 in_features=feats_train.shape[1], dropout=dropout)
    head.to(device)
    criterion = nn.CrossEntropyLoss()
    optim = make_optimizer(head, optimizer, lr, weight_decay)
    run_meta = {
        "phase": "phase5_head",
        "optimizer": optimizer,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "in_features": int(feats_train.shape[1]),
        "num_classes": int(len(split["classes"])),
        "seed": int(seed),
    }
    resume_keys = ("optimizer", "lr", "batch_size", "weight_decay",
                   "dropout", "in_features", "num_classes", "seed")
    save_dir = Path(save_dir) if save_dir is not None else None
    fit = fit_model(head, train_loader_f, val_loader_f, criterion, optim, device,
                    epochs, run_meta=run_meta, resume_keys=resume_keys,
                    resume=resume, save_dir=save_dir,
                    early_stopping=early_stopping, log=log)
    return head, fit


# ---------------------------------------------------------------------------
# Follow-up experiment: how tight should the MTCNN crop be?
# ---------------------------------------------------------------------------
class MarginCropDataset(Dataset):
    """Celebrity Faces split cropped on the fly with a given MTCNN box margin."""

    def __init__(self, paths, labels, idx_to_class, box_by_key, margin, transform):
        self.paths = list(paths)
        self.labels = list(labels)
        self.idx_to_class = dict(idx_to_class)
        self.box_by_key = dict(box_by_key)
        self.margin = None if margin is None else float(margin)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        label = int(self.labels[index])
        cls = self.idx_to_class[label]
        with Image.open(path) as im:
            image = im.convert("RGB")
        entry = self.box_by_key.get((cls, Path(path).name))
        if self.margin is not None and entry is not None and entry["detected"]:
            image = _crop_with_margin(image, entry["box"], margin=self.margin)
        else:
            image = image.resize((config.IMG_SIZE, config.IMG_SIZE),
                                 Image.Resampling.BILINEAR)
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _box_by_key(detection_df: pd.DataFrame) -> dict:
    """Map ``(class, file name)`` to the cached detection box details."""
    out = {}
    for _, row in detection_df.iterrows():
        box = None
        if bool(row["detected"]):
            box = (float(row["box_x1"]), float(row["box_y1"]),
                   float(row["box_x2"]), float(row["box_y2"]))
        out[(str(row["class"]), Path(str(row["source_path"])).name)] = {
            "detected": bool(row["detected"]),
            "box": box,
        }
    return out


def _evaluate_margin(model, paths, labels, idx_to_class, box_by_key, margin,
                     device, class_names, description):
    """Evaluate *model* on a split cropped to *margin* (``None`` = no crop)."""
    _, eval_tf = data.get_transforms(augment=False)
    dataset = MarginCropDataset(paths, labels, idx_to_class, box_by_key, margin,
                                eval_tf)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    out = predict_loader(model, loader, device, criterion=criterion)
    y_true = out["y_true"]
    probs = out["probs"]
    y_pred = probs.argmax(axis=1).astype(int)
    metrics_df, _, _, _, _ = compute_metrics(y_true, y_pred, probs, class_names)
    metrics = _metrics_dict(metrics_df)
    return {
        "description": description,
        "margin": margin,
        "loss": float(out["loss"]),
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision_macro": float(metrics["Precision (macro)"]),
        "recall_macro": float(metrics["Recall (macro)"]),
        "f1_macro": float(metrics["F1-score (macro)"]),
        "auc_macro": float(metrics["AUC (macro, one-vs-rest)"]),
        "top5_accuracy": float(metrics["Top-5 accuracy"]),
    }


def compute_framing_stats(detection_df: pd.DataFrame, mtcnn, seed=None,
                          margins=None, log=print) -> pd.DataFrame:
    """
    Compare how tightly a face fills the frame in Public Figures (source
    domain) and in the original Celebrity Faces images.

    Box fractions are measured with MTCNN on a deterministic sample of Public
    Figures test images (``PHASE5_FRAMING_SAMPLE_PER_CLASS`` per class) and
    taken from the cached Celebrity Faces detections.  Values above 1 mean the
    detected face box is larger than the image itself (the image is already a
    crop tighter than MTCNN's face box).  The expected coverage after cropping
    with margin ``m`` is ``1 / (1 + 2m)`` of the output frame for width and
    height (ignoring clipping at the image border).
    """
    seed = config.SEED if seed is None else int(seed)
    margins = config.PHASE5_MARGIN_SWEEP if margins is None else tuple(margins)

    def _measured_row(name, boxes, widths, heights, total=None):
        arr = np.asarray(boxes, dtype=float) if len(boxes) else np.zeros((0, 4))
        w = np.asarray(widths, dtype=float)
        h = np.asarray(heights, dtype=float)
        area = w * h
        covers = np.zeros(len(arr), dtype=bool)
        for i, (box, ww, hh) in enumerate(zip(arr, w, h)):
            covers[i] = (box[0] <= 0 and box[1] <= 0
                         and box[2] >= ww and box[3] >= hh)
        return {
            "Dataset": name, "Kind": "measured MTCNN box",
            "Images": int(total if total is not None else len(w)),
            "Detected": int(len(w)),
            "Box width frac mean": float(w.mean()) if len(w) else float("nan"),
            "Box width frac median": float(np.median(w)) if len(w) else float("nan"),
            "Box height frac mean": float(h.mean()) if len(h) else float("nan"),
            "Box height frac median": float(np.median(h)) if len(h) else float("nan"),
            "Box area frac mean": float(area.mean()) if len(area) else float("nan"),
            "Box area frac median": float(np.median(area)) if len(area) else float("nan"),
            "Fraction area > 1": float((area > 1).mean()) if len(area) else float("nan"),
            "Fraction covers frame": float(covers.mean()) if len(covers) else float("nan"),
        }

    # --- Public Figures sample (source-domain framing) ---------------------
    pf_split = data.split_public_figures(seed=seed)
    rng = np.random.default_rng(seed)
    by_class = {}
    for path, label in zip(pf_split["X_test"], pf_split["y_test"]):
        by_class.setdefault(int(label), []).append(path)
    n_per_class = int(config.PHASE5_FRAMING_SAMPLE_PER_CLASS)
    sample = []
    for label in sorted(by_class):
        paths = by_class[label]
        pick = rng.choice(len(paths), size=min(n_per_class, len(paths)),
                          replace=False)
        sample.extend(paths[i] for i in pick)
    log(f"  framing stats: running MTCNN on {len(sample)} Public Figures test images...")
    pf_boxes, pf_widths, pf_heights = [], [], []
    for path in sample:
        with Image.open(path) as im:
            image = im.convert("RGB")
            width, height = image.size
            boxes, probs = mtcnn.detect(image)
            box, _ = _select_main_face(boxes, probs)
        if box is None:
            continue
        pf_boxes.append(box)
        pf_widths.append((box[2] - box[0]) / width)
        pf_heights.append((box[3] - box[1]) / height)

    rows = [_measured_row("Public Figures (test sample)", pf_boxes,
                          pf_widths, pf_heights, total=len(sample))]

    # --- Celebrity Faces original framing (cached boxes) -------------------
    det = detection_df[detection_df["detected"]]
    cf_boxes, cf_widths, cf_heights = [], [], []
    for _, row in det.iterrows():
        with Image.open(row["source_path"]) as im:
            width, height = im.size
        cf_boxes.append((float(row["box_x1"]), float(row["box_y1"]),
                         float(row["box_x2"]), float(row["box_y2"])))
        cf_widths.append((float(row["box_x2"]) - float(row["box_x1"])) / width)
        cf_heights.append((float(row["box_y2"]) - float(row["box_y1"])) / height)
    rows.append(_measured_row("Celebrity Faces (original)", cf_boxes,
                              cf_widths, cf_heights, total=len(detection_df)))

    # --- Expected face-box coverage after cropping with each margin --------
    for margin in margins:
        frac = 1.0 / (1.0 + 2.0 * float(margin))
        area = frac * frac
        rows.append({
            "Dataset": f"MTCNN crop (margin {margin:+.2f})", "Kind": "expected after crop",
            "Images": int(len(detection_df)), "Detected": int(len(det)),
            "Box width frac mean": frac, "Box width frac median": frac,
            "Box height frac mean": frac, "Box height frac median": frac,
            "Box area frac mean": area, "Box area frac median": area,
            "Fraction area > 1": float("nan"), "Fraction covers frame": float("nan"),
        })
    return pd.DataFrame(rows)


def _build_margin_examples(detection_df, split, margins, n=None, seed=None):
    """Same test images cropped at every margin, for the comparison figure."""
    n = config.PHASE5_MARGIN_EXAMPLES if n is None else int(n)
    seed = config.SEED if seed is None else int(seed)
    boxes = _box_by_key(detection_df)
    idx_to_class = split["idx_to_class"]
    candidates = []
    for path, label in zip(split["X_test"], split["y_test"]):
        cls = idx_to_class[int(label)]
        entry = boxes.get((cls, Path(path).name))
        if entry is not None and entry["detected"]:
            candidates.append((path, cls, entry["box"]))
    if not candidates:
        return []
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    rows = []
    for idx in picks:
        path, cls, box = candidates[int(idx)]
        with Image.open(path) as im:
            image = im.convert("RGB")
            images = []
            for margin in margins:
                crop = _crop_with_margin(image, box, margin=margin)
                images.append(np.asarray(crop, dtype=np.uint8))
        rows.append({"title": f"{cls}\n{Path(path).name}", "images": images})
    return rows


def run_margin_experiment(transfer_model=None, split=None, detection_df=None,
                          output_dir=None, device=None, seed=None, margins=None,
                          save_outputs=True, log=print) -> dict:
    """
    Follow-up study: compare MTCNN crop margins (including negative margins
    that crop inside the detected face box, closer to the tightly cropped
    Public Figures images) using the same frozen transfer model and split.
    """
    seed = config.SEED if seed is None else int(seed)
    margins = config.PHASE5_MARGIN_SWEEP if margins is None else tuple(margins)
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    out_dir = (Path(config.PHASE5_OUTPUT_DIR) / config.PHASE5_MARGIN_DIR
               if output_dir is None else Path(output_dir))
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    if split is None:
        split = data.split_celebrity_faces(seed=seed)
    if detection_df is None:
        detection_csv = Path(config.PHASE5_OUTPUT_DIR) / "face_detection.csv"
        if not detection_csv.exists():
            raise FileNotFoundError(
                f"Cached Phase 5 detections not found: {detection_csv}")
        detection_df = pd.read_csv(detection_csv)
    if transfer_model is None:
        source_model, _ = load_source_model(device=dev)
        ckpt_path = Path(config.PHASE5_OUTPUT_DIR) / "transfer_model.pt"
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = ckpt.get("config", {}) or {}
        dropout = float(cfg.get("dropout", config.PHASE5_HEAD_DROPOUT))
        num_classes = int(cfg.get("num_classes", len(split["classes"])))
        head = build_classifier_head(num_classes, 256, dropout=dropout)
        head.load_state_dict(ckpt["head_state_dict"])
        transfer_model = build_transfer_model(
            source_model, head, num_classes=num_classes, dropout=dropout,
            device=dev)
    transfer_model.eval()

    class_names = list(split["classes"])
    idx_to_class = split["idx_to_class"]
    boxes = _box_by_key(detection_df)

    # 1) framing comparison (Public Figures vs original Celebrity Faces)
    mtcnn = build_mtcnn(device=dev)
    framing_stats = compute_framing_stats(detection_df, mtcnn, seed=seed,
                                          margins=margins, log=log)

    # 2) baseline (no crop) + margin sweep on validation and test splits
    rows = []
    baseline_val = _evaluate_margin(
        transfer_model, split["X_val"], split["y_val"], idx_to_class, boxes,
        None, dev, class_names, "Original (no crop)")
    baseline_test = _evaluate_margin(
        transfer_model, split["X_test"], split["y_test"], idx_to_class, boxes,
        None, dev, class_names, "Original (no crop)")
    rows.append({
        "Crop": "original (no crop)", "margin": None,
        "val_loss": baseline_val["loss"], "val_acc": baseline_val["accuracy"],
        "val_f1_macro": baseline_val["f1_macro"],
        "test_loss": baseline_test["loss"], "test_acc": baseline_test["accuracy"],
        "test_precision_macro": baseline_test["precision_macro"],
        "test_recall_macro": baseline_test["recall_macro"],
        "test_f1_macro": baseline_test["f1_macro"],
        "test_auc_macro": baseline_test["auc_macro"],
        "test_top5_acc": baseline_test["top5_accuracy"],
    })
    log(f"  margin sweep: original (no crop) val acc "
        f"{baseline_val['accuracy'] * 100:.2f}% | test acc "
        f"{baseline_test['accuracy'] * 100:.2f}%")

    for margin in margins:
        val_res = _evaluate_margin(
            transfer_model, split["X_val"], split["y_val"], idx_to_class, boxes,
            margin, dev, class_names, f"margin {margin:+.2f}")
        test_res = _evaluate_margin(
            transfer_model, split["X_test"], split["y_test"], idx_to_class, boxes,
            margin, dev, class_names, f"margin {margin:+.2f}")
        rows.append({
            "Crop": f"margin {margin:+.2f}", "margin": float(margin),
            "val_loss": val_res["loss"], "val_acc": val_res["accuracy"],
            "val_f1_macro": val_res["f1_macro"],
            "test_loss": test_res["loss"], "test_acc": test_res["accuracy"],
            "test_precision_macro": test_res["precision_macro"],
            "test_recall_macro": test_res["recall_macro"],
            "test_f1_macro": test_res["f1_macro"],
            "test_auc_macro": test_res["auc_macro"],
            "test_top5_acc": test_res["top5_accuracy"],
        })
        log(f"  margin {margin:+.2f}: val acc {val_res['accuracy'] * 100:.2f}% "
            f"| test acc {test_res['accuracy'] * 100:.2f}% "
            f"| F1 {test_res['f1_macro']:.4f} | AUC {test_res['auc_macro']:.4f}")
    margin_sweep = pd.DataFrame(rows)

    # 3) figures
    sweep_fig = viz.plot_margin_sweep(
        margin_sweep,
        title="MTCNN crop margin vs transfer accuracy (chance = 9.1%)")
    examples = _build_margin_examples(detection_df, split, margins, seed=seed)
    examples_fig = (viz.plot_margin_examples(
        examples, margins,
        title="Same test images cropped with each MTCNN margin "
              "(negative = tighter than detected box)") if examples else None)

    if save_outputs:
        margin_sweep.to_csv(out_dir / "margin_sweep.csv", index=False)
        framing_stats.to_csv(out_dir / "framing_stats.csv", index=False)
        sweep_fig.savefig(out_dir / "margin_sweep.png", dpi=150,
                          bbox_inches="tight")
        if examples_fig is not None:
            examples_fig.savefig(out_dir / "margin_examples.png", dpi=150,
                                 bbox_inches="tight")
        info = {
            "seed": int(seed),
            "margins": [float(m) for m in margins],
            "default_margin": float(config.PHASE5_FACE_MARGIN),
            "thresholds": [float(t) for t in config.PHASE5_MTCNN_THRESHOLDS],
            "source_model": str(load_source_model.__name__),
            "output_dir": str(out_dir),
        }
        (out_dir / "run_info.json").write_text(
            json.dumps(_jsonable(info), indent=2), encoding="utf-8")

    if examples_fig is not None:
        plt.close(examples_fig)
    plt.close(sweep_fig)
    return {
        "margin_sweep": margin_sweep,
        "framing_stats": framing_stats,
        "figures": {"margin_sweep": sweep_fig, "margin_examples": examples_fig},
        "run_info": {"margins": [float(m) for m in margins]},
        "output_dir": str(out_dir),
    }

# ---------------------------------------------------------------------------
# Phase 5 pipeline
# ---------------------------------------------------------------------------
def _build_comparison(original_eval, processed_eval) -> pd.DataFrame:
    rows = []
    for label, eval_out in (("Original Celebrity Faces", original_eval),
                            ("MTCNN-processed Celebrity Faces", processed_eval)):
        vals = _metrics_dict(eval_out["metrics"])
        row = {"Set": label, "Test loss": float(eval_out["test_loss"]),
               "Test accuracy": float(eval_out["test_acc"])}
        for metric in COMPARISON_METRICS:
            row[metric] = float(vals.get(metric, float("nan")))
        rows.append(row)
    return pd.DataFrame(rows)


def _format_summary_text(run_info, comparison, detection_summary,
                         head_fit) -> str:
    def pct(value):
        return f"{value * 100:.2f}%" if value == value else "n/a"

    orig = run_info["original_test"]
    proc = run_info["processed_test"]
    det = run_info["face_detection"]
    src = run_info["source_model"]
    lines = [
        "Phase 5 - Transfer Learning & Face Detection summary",
        f"Source model           : {src['model_class']} "
        f"({src.get('best_experiment')}, {src['trainable_params']:,} trainable params)",
        f"Source checkpoint      : {src['checkpoint_path']}",
        f"Transfer approach      : frozen backbone + new {run_info['num_classes']}-class "
        "classifier (only the classifier is trained)",
        f"Trainable head params  : {run_info['head_trainable_params']:,}",
        f"Frozen backbone params : {run_info['frozen_params']:,}",
        f"Head training          : {run_info['optimizer']} lr {run_info['lr']:g}, "
        f"batch {run_info['batch_size']}, weight decay {run_info['weight_decay']:g}, "
        f"dropout {run_info['dropout']:g}",
        f"Data                   : {run_info['train_samples']} train / "
        f"{run_info['val_samples']} val / {run_info['test_samples']} test "
        f"(Celebrity Faces, split seed {run_info['seed']})",
        f"Best head epoch        : {run_info['best_epoch']} | "
        f"val loss {run_info['best_val_loss']:.4f} | "
        f"val acc {pct(run_info['best_val_acc'])}",
        f"Face detection         : MTCNN thresholds {run_info['mtcnn']['thresholds']}, "
        f"keep_all={run_info['mtcnn']['keep_all']}, margin "
        f"{run_info['mtcnn']['margin']:g} | {det['detected']}/{det['total']} faces "
        f"({pct(det['detected'] / max(det['total'], 1))})",
        f"Original test          : loss {orig['loss']:.4f} | acc {pct(orig['accuracy'])}",
        f"MTCNN-processed test   : loss {proc['loss']:.4f} | acc {pct(proc['accuracy'])}",
        "Delta (processed - original): "
        f"acc {(proc['accuracy'] - orig['accuracy']) * 100:+.2f} pp | "
        f"loss {proc['loss'] - orig['loss']:+.4f}",
        f"Outputs                : {run_info['output_dir']}",
    ]
    return "\n".join(lines)


def run_phase5(phase3_dir=None, device=None, seed=None, epochs=None,
               batch_size=None, optimizer=None, lr=None, weight_decay=None,
               dropout=None, prepare_data=True, force_detection=False,
               save_outputs=True, output_dir=None, processed_dir=None,
               resume=True, early_stopping=None, mtcnn=None,
               run_margin_experiment_flag=True, log=print) -> dict:
    """
    Run the Phase 5 transfer-learning + face-detection pipeline.

    Returns a dict with ``model`` (full transfer model), ``head`` (trained
    classifier), ``head_fit``, ``split_original``, ``split_processed``,
    ``face_detection``, ``face_detection_summary``, ``metrics_original``,
    ``metrics_processed``, ``per_class_original``, ``per_class_processed``,
    ``comparison``, ``figures``, ``run_info`` and ``summary_text``.
    """
    seed = config.SEED if seed is None else int(seed)
    epochs = config.PHASE5_EPOCHS if epochs is None else int(epochs)
    batch_size = config.PHASE5_BATCH_SIZE if batch_size is None else int(batch_size)
    optimizer = config.PHASE5_OPTIMIZER if optimizer is None else str(optimizer)
    lr = config.PHASE5_LR if lr is None else float(lr)
    weight_decay = (config.PHASE5_WEIGHT_DECAY if weight_decay is None
                    else float(weight_decay))
    dropout = config.PHASE5_HEAD_DROPOUT if dropout is None else float(dropout)
    if early_stopping is None:
        early_stopping = dict(config.PHASE5_EARLY_STOPPING)
    set_seed(seed)

    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    out_dir = Path(config.PHASE5_OUTPUT_DIR if output_dir is None else output_dir)
    processed_dir = Path(config.PHASE5_FACE_DIR if processed_dir is None
                         else processed_dir)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    source_model, source_meta = load_source_model(phase3_dir=phase3_dir, device=dev)
    log(f"Phase 5: loaded source model {source_meta['model_class']} "
        f"({source_meta.get('best_experiment')}) with "
        f"{source_meta['num_classes']} classes from {source_meta['checkpoint_path']}")

    orig_root = Path(config.CELEBRITY_FACES_DIR)
    if not orig_root.is_dir():
        raise FileNotFoundError(
            f"Celebrity Faces dataset not found at {orig_root!r}. "
            "Run the dataset cell of notebooks/project_colab.ipynb first.")

    # ---- 1) face detection / processed dataset ---------------------------
    detection_csv = out_dir / "face_detection.csv"
    expected_total = sum(len(data.list_images(orig_root / c))
                         for c in data.celebrity_faces_classes(orig_root))
    cached = detection_csv.exists() and processed_dir.is_dir()
    if cached and not force_detection:
        detection_df = pd.read_csv(detection_csv)
        cached = (len(detection_df) == expected_total
                  and detection_df["processed_path"].map(lambda p: Path(p).is_file()).all())
    if prepare_data and not cached:
        log("  preparing MTCNN face dataset...")
        detection_df = prepare_face_dataset(
            src_dir=orig_root, dst_dir=processed_dir, mtcnn=mtcnn, device=dev,
            save_csv=detection_csv, log=log)
    elif cached and not force_detection:
        log(f"  reusing cached face detection ({len(detection_df)} images) "
            f"from {detection_csv}")
    elif not prepare_data:
        raise FileNotFoundError(
            f"No cached face detection found ({detection_csv}) and "
            "prepare_data=False. Run once with face detection enabled.")
    else:
        log("  re-running MTCNN face dataset (--force-detection)...")
        detection_df = prepare_face_dataset(
            src_dir=orig_root, dst_dir=processed_dir, mtcnn=mtcnn, device=dev,
            save_csv=detection_csv, log=log)
    detection_summary = summarize_face_detection(detection_df)

    # ---- 2) identical split on original + processed data ------------------
    split_original = data.split_celebrity_faces(seed=seed, root=orig_root)
    split_processed = map_split_to_dir(split_original, processed_dir)
    class_names = list(split_original["classes"])
    log(f"  split: {len(split_original['X_train'])} train / "
        f"{len(split_original['X_val'])} val / "
        f"{len(split_original['X_test'])} test (identical for processed)")

    # ---- 3) train the new classifier head on frozen features -------------
    head_dir = out_dir / "transfer_head" if save_outputs else None
    head, head_fit = train_classifier_head(
        source_model, split_original, dev, epochs=epochs, batch_size=batch_size,
        optimizer=optimizer, lr=lr, weight_decay=weight_decay, dropout=dropout,
        early_stopping=early_stopping, resume=resume, save_dir=head_dir,
        seed=seed, log=log)
    transfer_model = build_transfer_model(
        source_model, head, num_classes=len(class_names), dropout=dropout,
        device=dev)

    # ---- 4) evaluate on the original and processed test sets -------------
    criterion = nn.CrossEntropyLoss()
    _, _, test_loader_orig = data.build_loaders(
        split_original, batch_size=config.BATCH_SIZE, augment=False)
    _, _, test_loader_proc = data.build_loaders(
        split_processed, batch_size=config.BATCH_SIZE, augment=False)
    original_eval, original_figs = evaluate_model_on_test(
        transfer_model, test_loader_orig, criterion, dev, class_names,
        paths=split_original["X_test"], seed=seed,
        title_prefix="Transfer CNN (original)", test_title="Celebrity Faces original test",
        out_dir=(out_dir / "original") if save_outputs else None,
        reference_root=config.CELEBRITY_FACES_DIR, reference_split=None)
    processed_eval, processed_figs = evaluate_model_on_test(
        transfer_model, test_loader_proc, criterion, dev, class_names,
        paths=split_processed["X_test"], seed=seed,
        title_prefix="Transfer CNN (MTCNN)", test_title="Celebrity Faces MTCNN test",
        out_dir=(out_dir / "processed") if save_outputs else None,
        reference_root=config.PHASE5_FACE_DIR, reference_split=None)
    log(f"  original test acc {original_eval['test_acc'] * 100:.2f}% | "
        f"processed test acc {processed_eval['test_acc'] * 100:.2f}%")

    comparison = _build_comparison(original_eval, processed_eval)
    comparison_fig = viz.plot_transfer_comparison(
        comparison, COMPARISON_METRICS,
        title="Transfer model: original vs MTCNN-processed test set")
    detection_fig = build_detection_figure(detection_df, seed=seed)
    training_curves_fig = viz.plot_training_curves(
        head_fit["history"],
        title="Phase 5 classifier head - training curves (Celebrity Faces)")

    head_params = int(count_parameters(head, trainable_only=True))
    frozen_params = int(count_parameters(source_model, trainable_only=True)) - \
        int(count_parameters(source_model.classifier, trainable_only=True))

    run_info = {
        "phase": "Phase 5",
        "source_model": _jsonable(source_meta),
        "source_phase3_dir": source_meta["phase3_dir"],
        "num_classes": int(len(class_names)),
        "classes": list(class_names),
        "transfer_approach": ("freeze the Phase 3 backbone; train only a new "
                              "11-class classifier on frozen features"),
        "optimizer": optimizer,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "epochs": int(epochs),
        "best_epoch": int(head_fit["best_epoch"]),
        "best_val_acc": float(head_fit["best_val_acc"]),
        "best_val_loss": float(head_fit["best_val_loss"]),
        "stopped_early": bool(head_fit.get("stopped_early", False)),
        "stopped_epoch": head_fit.get("stopped_epoch"),
        "head_trainable_params": head_params,
        "frozen_params": frozen_params,
        "train_samples": int(len(split_original["X_train"])),
        "val_samples": int(len(split_original["X_val"])),
        "test_samples": int(len(split_original["X_test"])),
        "mtcnn": {
            "thresholds": [float(t) for t in config.PHASE5_MTCNN_THRESHOLDS],
            "keep_all": bool(config.PHASE5_MTCNN_KEEP_ALL),
            "margin": float(config.PHASE5_FACE_MARGIN),
            "processed_dir": str(processed_dir),
        },
        "face_detection": {
            "total": int(len(detection_df)),
            "detected": int(detection_df["detected"].sum()),
            "no_face": int((~detection_df["detected"]).sum()),
            "mean_faces": float(detection_df["n_faces"].mean()),
            "multi_face_images": int((detection_df["n_faces"] > 1).sum()),
        },
        "original_test": {
            "loss": float(original_eval["test_loss"]),
            "accuracy": float(original_eval["test_acc"]),
            "metrics": _jsonable(_metrics_dict(original_eval["metrics"])),
        },
        "processed_test": {
            "loss": float(processed_eval["test_loss"]),
            "accuracy": float(processed_eval["test_acc"]),
            "metrics": _jsonable(_metrics_dict(processed_eval["metrics"])),
        },
        "seed": int(seed),
        "device": str(dev),
        "output_dir": str(out_dir),
    }
    summary_text = _format_summary_text(run_info, comparison, detection_summary,
                                        head_fit)

    # ---- 5) save artifacts ----------------------------------------------
    if save_outputs:
        detection_df.to_csv(out_dir / "face_detection.csv", index=False)
        detection_summary.to_csv(out_dir / "face_detection_summary.csv", index=False)
        comparison.to_csv(out_dir / "comparison_original_vs_processed.csv", index=False)
        if detection_fig is not None:
            detection_fig.savefig(out_dir / "face_detection_grid.png", dpi=150,
                                  bbox_inches="tight")
        comparison_fig.savefig(out_dir / "comparison.png", dpi=150,
                               bbox_inches="tight")
        (out_dir / "architecture.txt").write_text(
            model_summary_text(transfer_model), encoding="utf-8")
        torch.save({
            "model_state_dict": transfer_model.state_dict(),
            "head_state_dict": head.state_dict(),
            "config": _jsonable(run_info),
        }, out_dir / "transfer_model.pt")
        if head_dir is not None:
            training_curves_fig.savefig(head_dir / "training_curves.png", dpi=150,
                                        bbox_inches="tight")
        (out_dir / "run_info.json").write_text(
            json.dumps(_jsonable(run_info), indent=2), encoding="utf-8")
        (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

    margin_result = None
    if run_margin_experiment_flag:
        log("  running MTCNN crop-margin follow-up experiment...")
        margin_result = run_margin_experiment(
            transfer_model=transfer_model, split=split_original,
            detection_df=detection_df,
            output_dir=out_dir / config.PHASE5_MARGIN_DIR,
            device=dev, seed=seed, save_outputs=save_outputs, log=log)
        margin_figs = margin_result.get("figures", {}) or {}
        figures = {
            "face_detection_grid": detection_fig,
            "comparison": comparison_fig,
            "training_curves": training_curves_fig,
            "original_confusion_matrix": original_figs.get("confusion_matrix"),
            "original_roc_curves": original_figs.get("roc_curves"),
            "original_sample_predictions": original_figs.get("sample_predictions"),
            "processed_confusion_matrix": processed_figs.get("confusion_matrix"),
            "processed_roc_curves": processed_figs.get("roc_curves"),
            "processed_sample_predictions": processed_figs.get("sample_predictions"),
            "margin_sweep": margin_figs.get("margin_sweep"),
            "margin_examples": margin_figs.get("margin_examples"),
        }
    else:
        figures = {
            "face_detection_grid": detection_fig,
            "comparison": comparison_fig,
            "training_curves": training_curves_fig,
            "original_confusion_matrix": original_figs.get("confusion_matrix"),
            "original_roc_curves": original_figs.get("roc_curves"),
            "original_sample_predictions": original_figs.get("sample_predictions"),
            "processed_confusion_matrix": processed_figs.get("confusion_matrix"),
            "processed_roc_curves": processed_figs.get("roc_curves"),
            "processed_sample_predictions": processed_figs.get("sample_predictions"),
        }
    for fig in figures.values():
        if fig is not None:
            plt.close(fig)

    return {
        "model": transfer_model,
        "head": head,
        "head_fit": head_fit,
        "source_model": source_model,
        "source_meta": source_meta,
        "split_original": split_original,
        "split_processed": split_processed,
        "face_detection": detection_df,
        "face_detection_summary": detection_summary,
        "margin_experiment": margin_result,
        "metrics_original": original_eval["metrics"],
        "metrics_processed": processed_eval["metrics"],
        "per_class_original": original_eval["per_class"],
        "per_class_processed": processed_eval["per_class"],
        "top_confusions_original": original_eval["top_confusions"],
        "top_confusions_processed": processed_eval["top_confusions"],
        "predictions_original": original_eval["predictions"],
        "predictions_processed": processed_eval["predictions"],
        "comparison": comparison,
        "figures": figures,
        "run_info": run_info,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
        "loaded_from_snapshot": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 5 - Transfer Learning & Face Detection")
    parser.add_argument("--phase3-dir", type=str, default=None,
                        help="saved Phase 3 outputs directory (source model)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="where to write Phase 5 outputs (default: outputs/phase5)")
    parser.add_argument("--processed-dir", type=str, default=None,
                        help="where to save/reuse the MTCNN-processed images")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--epochs", type=int, default=None,
                        help="max epochs for the new classifier head")
    parser.add_argument("--skip-detection", action="store_true",
                        help="reuse an existing processed dataset / face_detection.csv")
    parser.add_argument("--force-detection", action="store_true",
                        help="regenerate the face crops even if a cache exists")
    parser.add_argument("--no-resume", action="store_true",
                        help="retrain the classifier head from scratch")
    parser.add_argument("--no-save", action="store_true",
                        help="do not write outputs/phase5")
    parser.add_argument("--no-margin-sweep", action="store_true",
                        help="skip the follow-up MTCNN crop-margin experiment")
    parser.add_argument("--margin-sweep-only", action="store_true",
                        help="only run the MTCNN crop-margin follow-up using "
                             "the saved transfer model and cached detections")
    args = parser.parse_args(argv)

    if args.margin_sweep_only:
        out_dir = (Path(config.PHASE5_OUTPUT_DIR) / config.PHASE5_MARGIN_DIR
                   if args.output_dir is None
                   else Path(args.output_dir) / config.PHASE5_MARGIN_DIR)
        res = run_margin_experiment(
            output_dir=out_dir, device=args.device,
            save_outputs=not args.no_save)
        print()
        print("Framing statistics:")
        print(res["framing_stats"].round(4).to_string(index=False))
        print()
        print("Margin sweep:")
        print(res["margin_sweep"].round(4).to_string(index=False))
        print()
        print("Outputs written to:", res["output_dir"])
        return

    res = run_phase5(
        phase3_dir=args.phase3_dir,
        output_dir=args.output_dir,
        processed_dir=args.processed_dir,
        device=args.device,
        epochs=args.epochs,
        prepare_data=not args.skip_detection,
        force_detection=args.force_detection,
        resume=not args.no_resume,
        save_outputs=not args.no_save,
        run_margin_experiment_flag=not args.no_margin_sweep,
    )

    print()
    print(res["summary_text"])
    print()
    print("Comparison (original vs MTCNN-processed):")
    print(res["comparison"].round(4).to_string(index=False))
    print()
    print("Face detection summary:")
    print(res["face_detection_summary"].round(4).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
