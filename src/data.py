"""
Dataset exploration, splitting and DataLoader construction for the Face
Recognition CNN project.

Two datasets are used:

* **Public Figures**  — ``<person>/{train,test}/`` (50 classes, 350 + 80 images each).
* **Celebrity Faces** — ``<celebrity>/``           (11 classes, no predefined split).

``torch`` is imported lazily (only inside the functions that really need it) so the
pure-exploration helpers stay importable in a minimal environment.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# Low-level folder helpers
# ---------------------------------------------------------------------------
def list_images(folder) -> list[str]:
    """Return a sorted list of image file paths inside *folder* (non-recursive)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        str(p) for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    )


def class_reference_image(class_name, root=None, split=None):
    """Return a deterministic example image path for *class_name*.

    Works for both the ``<class>/<split>/`` layout (Public Figures) and the flat
    ``<class>/`` layout (Celebrity Faces).  ``split`` (e.g. ``"test"``) is tried
    first, then ``test`` / ``train`` and finally the class folder itself.  Returns
    ``None`` when the class or an image cannot be found.
    """
    if root is None:
        root = config.PUBLIC_FIGURES_DIR
    cls_dir = Path(root) / str(class_name)
    candidates = []
    if split:
        candidates.append(cls_dir / str(split))
    candidates += [cls_dir / "test", cls_dir / "train", cls_dir]
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        imgs = list_images(cand)
        if imgs:
            return imgs[0]
    return None


def index_per_person(root, split: str) -> list[tuple[str, str]]:
    """Layout ``root/<class>/<split>/*.jpg`` -> list of ``(path, class_name)``."""
    root = Path(root)
    items = []
    for cls_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for p in list_images(cls_dir / split):
            items.append((p, cls_dir.name))
    return items


def index_flat(root) -> list[tuple[str, str]]:
    """Layout ``root/<class>/*.jpg`` -> list of ``(path, class_name)``."""
    root = Path(root)
    items = []
    for cls_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for p in list_images(cls_dir):
            items.append((p, cls_dir.name))
    return items


def tree_lines(root, max_depth: int = 2) -> list[str]:
    """Return a compact directory tree (list of strings) annotated with image counts."""
    root = Path(root)
    lines = [str(root)]
    for dirpath, dirnames, filenames in os.walk(root):
        dirpath = Path(dirpath)
        depth = len(dirpath.relative_to(root).parts)
        if depth > max_depth:
            dirnames[:] = []
            continue
        n_img = sum(1 for f in filenames if Path(f).suffix.lower() in IMG_EXTENSIONS)
        lines.append("    " * depth + f"|- {dirpath.name}/   ({n_img} images)")
        if depth == max_depth:
            dirnames[:] = []
    return lines


# ---------------------------------------------------------------------------
# Class lists and count tables
# ---------------------------------------------------------------------------
def public_figures_classes() -> list[str]:
    root = Path(config.PUBLIC_FIGURES_DIR)
    return sorted(d.name for d in root.iterdir() if d.is_dir())


def celebrity_faces_classes(root=None) -> list[str]:
    root = Path(config.CELEBRITY_FACES_DIR if root is None else root)
    return sorted(d.name for d in root.iterdir() if d.is_dir())


def count_public_figures() -> pd.DataFrame:
    """Per-class train / test image counts for the Public Figures dataset."""
    root = Path(config.PUBLIC_FIGURES_DIR)
    rows = []
    for cls in public_figures_classes():
        n_train = len(list_images(root / cls / "train"))
        n_test  = len(list_images(root / cls / "test"))
        rows.append({"Class (person)": cls, "Train": n_train, "Test": n_test,
                     "Total": n_train + n_test})
    df = pd.DataFrame(rows)
    df.loc["-- TOTAL --"] = ["-- TOTAL --", df["Train"].sum(),
                             df["Test"].sum(), df["Total"].sum()]
    return df


def count_celebrity_faces(root=None) -> pd.DataFrame:
    """Per-class image counts for the Celebrity Faces dataset."""
    root = Path(config.CELEBRITY_FACES_DIR if root is None else root)
    rows = [{"Class (celebrity)": c, "Images": len(list_images(root / c))}
            for c in celebrity_faces_classes(root)]
    df = pd.DataFrame(rows)
    df.loc["-- TOTAL --"] = ["-- TOTAL --", df["Images"].sum()]
    return df


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_public_figures(val_ratio=None, seed=None) -> dict:
    """
    Split Public Figures into train / validation / test.

    The original ``train`` folder is split **80/20** (stratified) into
    train / validation; the original ``test`` folder is used as-is.
    """
    val_ratio = config.PF_VAL_RATIO if val_ratio is None else val_ratio
    seed      = config.SEED if seed is None else seed

    classes = public_figures_classes()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    train_items = index_per_person(config.PUBLIC_FIGURES_DIR, "train")
    test_items  = index_per_person(config.PUBLIC_FIGURES_DIR, "test")

    X = [p for p, _ in train_items]
    y = [class_to_idx[c] for _, c in train_items]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_ratio, stratify=y, random_state=seed)

    X_test = [p for p, _ in test_items]
    y_test = [class_to_idx[c] for _, c in test_items]

    return {
        "classes": classes, "class_to_idx": class_to_idx, "idx_to_class": idx_to_class,
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
    }


def split_celebrity_faces(train_ratio=None, val_ratio=None, test_ratio=None,
                          seed=None, root=None) -> dict:
    """Stratified train / validation / test split for Celebrity Faces (default 70/15/15).

    ``root`` lets callers build the identical split over a processed copy of the
    dataset (e.g. the MTCNN-cropped images in Phase 5) as long as the class
    folders and file names match the original dataset.
    """
    train_ratio = config.CF_TRAIN_RATIO if train_ratio is None else train_ratio
    val_ratio   = config.CF_VAL_RATIO   if val_ratio   is None else val_ratio
    test_ratio  = config.CF_TEST_RATIO  if test_ratio  is None else test_ratio
    seed        = config.SEED if seed is None else seed
    root        = config.CELEBRITY_FACES_DIR if root is None else root

    classes = celebrity_faces_classes(root)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    items = index_flat(root)
    X = [p for p, _ in items]
    y = [class_to_idx[c] for _, c in items]

    # 1) carve out the test set  2) split the remainder into train / validation
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=seed)
    val_of_trainval = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_of_trainval,
        stratify=y_trainval, random_state=seed)

    return {
        "classes": classes, "class_to_idx": class_to_idx, "idx_to_class": idx_to_class,
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
    }


def split_summary(paths, labels, idx_to_class, order) -> pd.Series:
    """Number of images per class for one subset, reindexed to *order*."""
    s = pd.Series([idx_to_class[l] for l in labels]).value_counts()
    return s.reindex(order, fill_value=0).astype(int)


def save_split_csv(paths, labels, idx_to_class, split_name, csv_path):
    """Write ``path,label,class,split`` rows for one subset to *csv_path*."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "path":  list(paths),
        "label": list(labels),
        "class": [idx_to_class[l] for l in labels],
        "split": split_name,
    }).to_csv(csv_path, index=False)


# ---------------------------------------------------------------------------
# Torch-dependent pieces (imported lazily)
# ---------------------------------------------------------------------------
class ImageListDataset:
    """A simple ``torch.utils.data.Dataset`` built from explicit lists of paths/labels."""

    def __init__(self, paths, labels, class_to_idx=None, transform=None):
        self.paths = list(paths)
        self.labels = list(labels)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[idx])


def get_transforms(img_size=None, augment=False):
    """
    Return ``(train_tf, eval_tf)``.

    With ``augment=False`` (Phase 1/2 baseline) the train and eval transforms are
    identical: resize to ``img_size``, ToTensor, normalise to ``[-1, 1]``.
    With ``augment=True`` (Phase 3) the training transform adds mild,
    face-preserving augmentation (horizontal flip, small rotation, colour
    jitter); validation/test always use the plain eval transform.
    """
    from torchvision import transforms
    img_size = config.IMG_SIZE if img_size is None else img_size
    norm = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    eval_tf = transforms.Compose([transforms.Resize((img_size, img_size)),
                                  transforms.ToTensor(), norm])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def build_loaders(split: dict, transform_train=None, transform_eval=None,
                  batch_size=None, num_workers=None, augment=False):
    """Build ``(train_loader, val_loader, test_loader)`` for one split dict."""
    from torch.utils.data import DataLoader
    train_tf, eval_tf = get_transforms(augment=augment)
    transform_train = transform_train or train_tf
    transform_eval  = transform_eval  or eval_tf
    batch_size  = config.BATCH_SIZE  if batch_size  is None else batch_size
    num_workers = config.NUM_WORKERS if num_workers is None else num_workers

    c2i = split["class_to_idx"]
    train_ds = ImageListDataset(split["X_train"], split["y_train"], c2i, transform_train)
    val_ds   = ImageListDataset(split["X_val"],   split["y_val"],   c2i, transform_eval)
    test_ds  = ImageListDataset(split["X_test"],  split["y_test"],  c2i, transform_eval)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
