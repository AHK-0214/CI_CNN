"""
Bonus feature - "Celebrity Twin": which of the 11 celebrities do I look like?

This is a *packaging* layer on top of Phase 5: it trains nothing new, and reuses
the two pieces that are already there

* the **MTCNN detector** (``src.phase5.build_mtcnn``) that crops/aligned every
  Celebrity Faces image in Phase 5 part (T), and
* the **fine-tuned 11-class transfer model** saved in
  ``outputs/phase5/transfer_model.pt`` (frozen Phase 3 backbone + trained head).

For any photo the pipeline is exactly the training-time preprocessing:

1. detect the main face with MTCNN (largest box, ties broken by detector
   probability) and crop it with the Phase 5 margin (``PHASE5_FACE_MARGIN``),
   resized to 224 x 224;
2. run the crop through the transfer model and take the **full softmax vector**
   over the 11 identities (not just ``argmax``);
3. present a **ranked top-k list** with percentages and a caption that depends
   on how confident the top match is
   (>70% "uncanny resemblance", 40-70% "strong vibes, with a hint of ...",
   <40% "unique blend - closest match is ...");
4. render a side-by-side comparison and a shareable **"Twin Certificate"**.

The module also produces the demo artifacts used in the report
(``outputs/phase5/celebrity_twin/``)::

    twins_predictions.csv          one row per demo photo (top-3 + caption)
    twins_test_predictions.csv     per-test-image twin of the whole test split
    twins_consistency.csv          per-class "is the top-1 twin correct?" table
    twins_pipeline.png             input photo -> detected/cropped face
    twins_rankings.png             top-3 bar chart for every demo photo
    certificates.png               grid of the Twin Certificates
    certificates/<name>.png        the individual certificate cards
    references/<name>.png          celebrity reference photos used on the cards
    run_info.json / summary.txt / summary.md

The demo photos are **Public Figures test images** - real faces of 50 people the
11-class model has never seen - plus two held-out Celebrity Faces test images as
a sanity check.  That is the honest stand-in for "a user uploads their own
photo", and the results show the limitation that the ranking is only ever
relative to the 11 celebrities.

Interactive use (Gradio: upload / webcam, ranked bar chart, certificate):

    python -m src.celebrity_twin --app          # local, add --share for a link
    python -m src.celebrity_twin --image me.jpg # one photo, printed ranking

Batch demo artifacts for the report::

    python -m src.celebrity_twin                # writes outputs/phase5/celebrity_twin/

``gradio`` is only needed for the app and is imported lazily (same policy as
``facenet-pytorch`` for Phase 5): ``pip install gradio``.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from . import config, data, viz
from .engine import get_device, set_seed
from .model import ImprovedCNN
from .phase5 import (_crop_with_margin, _jsonable, _select_main_face,
                     build_classifier_head, build_mtcnn)

# Same normalisation / resizing as the Phase 5 training pipeline.
IMG_SIZE = config.IMG_SIZE

# Twin Certificate palette.
_CERT_BG = (252, 247, 238)
_CERT_INK = (33, 33, 33)
_CERT_MUTED = (112, 105, 96)
_CERT_GOLD = (191, 152, 74)
_CERT_ACCENT = (52, 73, 128)

_FONT_REGULAR = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "DejaVuSans.ttf",
)
_FONT_BOLD = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "DejaVuSans-Bold.ttf",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _as_pil(image) -> Image.Image:
    """Path / PIL image / numpy array -> a detached RGB ``PIL.Image``."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    return Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")


def _slug(text) -> str:
    """File-name-safe version of a class name (e.g. ``robert_downey_jr``)."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(text)).strip("_").lower()
    return slug or "twin"


def _load_font(size, bold=False):
    """A TrueType font when available, otherwise Pillow's built-in default."""
    candidates = list(_FONT_BOLD if bold else _FONT_REGULAR)
    try:                                   # matplotlib ships DejaVu (also on Colab)
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates.append(str(Path(matplotlib.get_data_path())
                              / "fonts" / "ttf" / name))
    except Exception:
        pass
    for path in candidates:
        try:
            return ImageFont.truetype(path, int(size))
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:                      # Pillow < 10.1
        return ImageFont.load_default()


def _text_size(draw, text, font):
    x1, y1, x2, y2 = draw.textbbox((0, 0), str(text), font=font)
    return x2 - x1, y2 - y1


def _draw_center(draw, cx, y, text, font, fill):
    """Draw *text* horizontally centred on *cx* with its top at *y*."""
    x1, y1, x2, _ = draw.textbbox((0, 0), str(text), font=font)
    draw.text((cx - (x2 - x1) / 2 - x1, y - y1), str(text), font=font, fill=fill)


def _wrap(draw, text, font, max_width):
    """Greedy word wrap for a PIL ``ImageDraw`` context."""
    words, lines, current = str(text).split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if _text_size(draw, candidate, font)[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _square(image, size) -> Image.Image:
    """Centre-crop *image* to a square and resize it to ``size x size``."""
    img = _as_pil(image)
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((int(size), int(size)), Image.Resampling.LANCZOS)


def _circle_mask(size) -> Image.Image:
    """Antialiased circular alpha mask (drawn at 4x then downsampled)."""
    big = 4 * int(size)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    return mask.resize((int(size), int(size)), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Public Figures (50-class) twin model - a finer-grained alternative
# ---------------------------------------------------------------------------
def load_public_twin_model(phase3_dir=None, device=None):
    """
    Load the saved Phase 3 model (50 Public Figures identities, 94 % accurate).

    The 11-class celebrity head was trained on so few people that any uploaded
    face gets squeezed into 11 forced buckets (mean top-1 confidence ~32 %).
    For a finer-grained "which famous person do I look like?" answer, the saved
    Phase 3 ``ImprovedCNN`` (``E2_no_dropout``, 50 classes, 94.17 % test
    accuracy on Public Figures) can rank a photo against 50 identities instead.
    The output is still a closed-set ranking over famous people - not a general
    face-similarity measure - but a much larger one.

    Returns ``(model, meta)`` with the 50 class names in label order.
    """
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    from .artifacts import find_phase3_output_dir
    p3 = find_phase3_output_dir(phase3_dir)
    ckpt_path = p3 / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Saved Phase 3 model weights not found: {ckpt_path}. "
            "Run `python -m src.phase3` first.")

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
    for param in model.parameters():
        param.requires_grad = False

    classes = data.public_figures_classes()
    if len(classes) != num_classes:
        raise ValueError(
            f"Phase 3 model has {num_classes} classes but "
            f"{len(classes)} Public Figures folders were found "
            f"({config.PUBLIC_FIGURES_DIR}).")
    meta = {
        "phase3_dir": str(p3),
        "checkpoint_path": str(ckpt_path),
        "num_classes": num_classes,
        "classes": classes,
        "dropout": dropout,
        "best_experiment": ckpt_cfg.get("name"),
        "best_epoch": int(ckpt.get("epoch", 0)),
        "best_val_acc": float(ckpt.get("val_accuracy", float("nan"))),
        "device": str(dev),
    }
    return model, meta


def load_twin_model(phase5_dir=None, device=None):
    """
    Load the saved Phase 5 transfer model (frozen backbone + 11-class head).

    Returns ``(model, meta)`` where ``meta`` contains the class names in label
    order (the order the head was trained with), the dropouts read from the
    checkpoint and where the weights came from.  Nothing is trained here.
    """
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    p5 = Path(config.PHASE5_OUTPUT_DIR if phase5_dir is None else phase5_dir)
    ckpt_path = p5 / "transfer_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Saved Phase 5 transfer model not found: {ckpt_path}. "
            "Run `python -m src.phase5` first (or point --phase5-dir at a "
            "snapshot that contains transfer_model.pt).")

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ckpt.get("config", {}) or {}
    state = ckpt.get("model_state_dict", {})
    head_state = ckpt.get("head_state_dict")
    if head_state is None:
        raise ValueError(f"{ckpt_path} does not contain the trained head weights "
                         "(head_state_dict missing).")

    classes = [str(c) for c in (cfg.get("classes") or [])]
    num_classes = int(cfg.get("num_classes", len(classes) or 0))
    if not classes:
        # Fall back to the dataset folders: ``sorted(class folders)`` is the
        # label order used by ``data.split_celebrity_faces``.
        classes = data.celebrity_faces_classes()
    if len(classes) != num_classes or num_classes <= 0:
        raise ValueError(
            f"Inconsistent class list in {ckpt_path}: "
            f"{len(classes)} names vs num_classes={num_classes}.")

    head_dropout = float(cfg.get("dropout", config.PHASE5_HEAD_DROPOUT))
    source_meta = cfg.get("source_model", {}) or {}
    source_dropout = float(source_meta.get("dropout", 0.0))

    head = build_classifier_head(num_classes, 256, dropout=head_dropout)
    head.load_state_dict(head_state)

    model = ImprovedCNN(num_classes=num_classes, dropout=source_dropout)
    features_state = {k[len("features."):]: v for k, v in state.items()
                      if k.startswith("features.")}
    model.features.load_state_dict(features_state)
    model.classifier = head
    model.num_classes = num_classes
    model.to(dev)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    meta = {
        "phase5_dir": str(p5),
        "checkpoint_path": str(ckpt_path),
        "num_classes": num_classes,
        "classes": classes,
        "head_dropout": head_dropout,
        "source_dropout": source_dropout,
        "source_experiment": source_meta.get("best_experiment"),
        "best_epoch": cfg.get("best_epoch"),
        "best_val_acc": cfg.get("best_val_acc"),
        "device": str(dev),
    }
    return model, meta


# ---------------------------------------------------------------------------
# Face detection -> probabilities -> ranking -> caption
# ---------------------------------------------------------------------------
def prepare_face(image, mtcnn=None, margin=None) -> dict:
    """
    Detect the main face in *image* and crop it like the Phase 5 preprocessing.

    Returns a dict with ``face`` (224 x 224 crop), ``original``, ``detected``,
    ``n_faces``, ``selected_prob`` and ``box``.  When no face is found the
    resized original is returned (the same fallback Phase 5 uses for its
    processed dataset) with ``detected=False`` so callers can warn the user.
    """
    img = _as_pil(image)
    if mtcnn is None:
        mtcnn = build_mtcnn()
    boxes, probs = mtcnn.detect(img)
    box, prob = _select_main_face(boxes, probs)
    detected = box is not None
    face = (_crop_with_margin(img, box, margin=margin) if detected
            else img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR))
    return {
        "original": img,
        "face": face,
        "detected": bool(detected),
        "n_faces": int(0 if boxes is None else len(boxes)),
        "selected_prob": float(prob) if prob is not None else float("nan"),
        "box": tuple(float(v) for v in box) if detected else None,
    }


def predict_probabilities(face, model, class_names, device=None) -> dict:
    """Softmax probabilities over the 11 classes for one cropped face."""
    dev = get_device(device if device is not None else "auto")
    _, eval_tf = data.get_transforms(augment=False)
    tensor = eval_tf(_as_pil(face)).unsqueeze(0).to(dev)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    if len(probs) != len(class_names):
        raise ValueError(f"Model outputs {len(probs)} classes but "
                         f"{len(class_names)} names were given.")
    return {str(name): float(p) for name, p in zip(class_names, probs)}


def rank_probabilities(probabilities, top_k=None) -> list[dict]:
    """``{class: prob}`` -> ranked ``[{"rank", "class", "score"}, ...]``."""
    top_k = config.PHASE5_TWIN_TOP_K if top_k is None else int(top_k)
    items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    if top_k > 0:
        items = items[:top_k]
    return [{"rank": i + 1, "class": str(cls), "score": float(score)}
            for i, (cls, score) in enumerate(items)]


def confidence_band(top_score) -> str:
    """``"high"`` (>70%), ``"medium"`` (40-70%) or ``"low"`` (<40%)."""
    score = float(top_score)
    if score > config.PHASE5_TWIN_HIGH_CONFIDENCE:
        return "high"
    if score >= config.PHASE5_TWIN_MEDIUM_CONFIDENCE:
        return "medium"
    return "low"


def twin_caption(probabilities) -> str:
    """
    Human verdict for a probability vector, thresholded on the top-1 score.

    >70% "uncanny resemblance", 40-70% "strong vibes, with a hint of ...",
    otherwise "unique blend - closest match is ...".
    """
    ranking = rank_probabilities(probabilities, top_k=len(probabilities))
    if not ranking:
        return "No prediction available."
    top = ranking[0]
    band = confidence_band(top["score"])
    if band == "high":
        return f"Uncanny resemblance to {top['class']}!"
    if band == "medium":
        second = ranking[1]["class"] if len(ranking) > 1 else top["class"]
        return (f"Strong {top['class']} vibes, with a hint of {second}.")
    return (f"You're a unique blend - no strong match, but closest to "
            f"{top['class']}.")


def analyze_face(image, model, class_names, mtcnn=None, device=None,
                 margin=None, top_k=None) -> dict:
    """
    Full single-photo pipeline: detect/crop -> softmax -> ranking -> caption.

    Returns a dict with the detection details (``detected``, ``n_faces``,
    ``box``), the ``face``/``original`` PIL images, the full ``probabilities``
    vector, the ranked ``ranking`` list and the ``caption``/``band``.
    """
    det = prepare_face(image, mtcnn=mtcnn, margin=margin)
    probabilities = predict_probabilities(det["face"], model, class_names,
                                          device=device)
    ranking = rank_probabilities(probabilities, top_k=top_k)
    out = dict(det)
    out.update({
        "probabilities": probabilities,
        "ranking": ranking,
        "top_class": ranking[0]["class"],
        "top_score": ranking[0]["score"],
        "second_class": ranking[1]["class"] if len(ranking) > 1 else None,
        "second_score": ranking[1]["score"] if len(ranking) > 1 else None,
        "caption": twin_caption(probabilities),
        "band": confidence_band(ranking[0]["score"]),
    })
    return out


# ---------------------------------------------------------------------------
# Reference photos
# ---------------------------------------------------------------------------
def reference_image_path(class_name, split=None, root=None, prefer_large=True) -> str:
    """
    Deterministic reference photo for *class_name* (a celebrity or a Public
    Figure).

    Prefers the highest-resolution image (Public Figures photos are small);
    uses the **train** split when *split* is given (so the reference is not a
    test image), falling back to the first image of the class folder.
    """
    root = config.CELEBRITY_FACES_DIR if root is None else root
    if isinstance(split, str):
        split = None                    # split names ("train"/"test") are only
                                        # hints for class_reference_image below
    if split is not None and class_name in split["class_to_idx"]:
        idx = int(split["class_to_idx"][class_name])
        paths = [p for p, label in zip(split["X_train"], split["y_train"])
                 if int(label) == idx]
        if paths:
            if prefer_large:
                sizes = []
                for p in paths:
                    try:
                        with Image.open(p) as im:
                            sizes.append((im.width * im.height, p))
                    except Exception:
                        continue
                if sizes:
                    return str(max(sizes)[1])
            return str(paths[len(paths) // 2])
    path = data.class_reference_image(class_name, root=root, split="train")
    if path is None:
        raise FileNotFoundError(
            f"No reference image found for {class_name!r} under "
            f"{config.CELEBRITY_FACES_DIR}.")
    return str(path)


def reference_face(class_name, split=None, size=600, root=None) -> Image.Image:
    """Square, face-friendly reference portrait for the certificate."""
    return _square(reference_image_path(class_name, split=split, root=root), size)


# ---------------------------------------------------------------------------
# Twin Certificate + side-by-side card (PIL, no matplotlib needed)
# ---------------------------------------------------------------------------
def render_certificate(face, reference, class_name, score, caption,
                       second_class=None, second_score=None,
                       num_classes=11, model_label=None) -> Image.Image:
    """
    The shareable "Twin Certificate" card.

    Left circle: the user's cropped face, right circle: the celebrity reference,
    with the match percentage, the auto-generated caption and a runner-up line.
    Pure Pillow drawing so it works in a notebook, a Gradio app and a CLI alike.
    ``num_classes`` / ``model_label`` adapt the small print to the ranking model
    (11 celebrities from Phase 5 or the 50 Public Figures from Phase 3).
    """
    width, height = 1200, 760
    canvas = Image.new("RGB", (width, height), _CERT_BG)
    draw = ImageDraw.Draw(canvas)

    draw.rounded_rectangle((26, 26, width - 26, height - 26), radius=28,
                           outline=_CERT_GOLD, width=5)
    draw.rounded_rectangle((44, 44, width - 44, height - 44), radius=18,
                           outline=_CERT_INK, width=2)

    _draw_center(draw, width / 2, 74, "CELEBRITY TWIN CERTIFICATE",
                 _load_font(44, bold=True), _CERT_INK)
    _draw_center(draw, width / 2, 136,
                 model_label or f"Faces Celebrity - {num_classes}-class model (Phase 5)",
                 _load_font(19), _CERT_MUTED)

    radius = 148
    cy = 380
    centers = {"you": 318, "twin": 882}
    radius_mask = _circle_mask(2 * radius)
    canvas.paste(_circle(face, 2 * radius), (centers["you"] - radius,
                                             cy - radius), radius_mask)
    canvas.paste(_circle(reference, 2 * radius), (centers["twin"] - radius,
                                                  cy - radius), radius_mask)
    for cx in centers.values():
        draw.ellipse((cx - radius - 5, cy - radius - 5,
                      cx + radius + 5, cy + radius + 5),
                     outline=_CERT_GOLD, width=5)

    _draw_center(draw, centers["you"], 196, "YOUR PHOTO", _load_font(17, bold=True),
                 _CERT_MUTED)
    _draw_center(draw, centers["twin"], 196, "YOUR TWIN", _load_font(17, bold=True),
                 _CERT_MUTED)

    # match score between the two circles
    _draw_center(draw, width / 2, 258, "MATCH", _load_font(20, bold=True),
                 _CERT_MUTED)
    _draw_center(draw, width / 2, 286, f"{score * 100:.0f}%", _load_font(62, bold=True),
                 _CERT_ACCENT)
    band = confidence_band(score)
    _draw_center(draw, width / 2, 372,
                 {"high": "high confidence", "medium": "medium confidence",
                  "low": "low confidence"}[band],
                 _load_font(17), _CERT_MUTED)
    diamond = [(width / 2, 410), (width / 2 + 14, 424),
               (width / 2, 438), (width / 2 - 14, 424)]
    draw.polygon(diamond, fill=_CERT_GOLD)

    name_font = _load_font(28, bold=True)
    _draw_center(draw, centers["you"], 550, "YOU", name_font, _CERT_INK)
    twin_font = _load_font(28 if len(class_name) <= 16 else 23, bold=True)
    _draw_center(draw, centers["twin"], 550, class_name, twin_font, _CERT_INK)

    caption_font = _load_font(24)
    lines = _wrap(draw, caption, caption_font, width - 260)[:2]
    y = 606
    for line in lines:
        _draw_center(draw, width / 2, y, line, caption_font, _CERT_INK)
        y += 33

    if second_class:
        extra = f"Runner-up: {second_class}"
        if second_score is not None:
            extra += f" ({second_score * 100:.0f}%)"
        _draw_center(draw, width / 2, 678, extra, _load_font(17), _CERT_MUTED)

    _draw_center(draw, width / 2, 700,
                 f"For entertainment only - the closest of {num_classes} "
                 "identities, not a measure of real facial similarity.",
                 _load_font(14), _CERT_MUTED)
    return canvas


def _circle(image, size) -> Image.Image:
    """Square resize for the circular certificate frames."""
    return _square(image, size).resize((int(size), int(size)),
                                       Image.Resampling.LANCZOS)


def render_side_by_side(face, reference, class_name, score, ranking,
                        caption) -> Image.Image:
    """
    Card for the Gradio app: detected face left, celebrity reference right and
    the ranked percentages on the right-hand side.
    """
    width, height = 1040, 460
    card = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(220, 220, 220), width=2)

    side = 300
    top = 96
    card.paste(_square(face, side), (30, top))
    card.paste(_square(reference, side), (360, top))
    draw.rectangle((30, top, 30 + side, top + side), outline=(180, 180, 180), width=2)
    draw.rectangle((360, top, 360 + side, top + side), outline=(180, 180, 180), width=2)
    _draw_center(draw, 30 + side / 2, 66, "DETECTED FACE", _load_font(17, bold=True),
                 _CERT_MUTED)
    _draw_center(draw, 360 + side / 2, 66, "TOP MATCH", _load_font(17, bold=True),
                 _CERT_MUTED)

    x = 700
    name_font = _load_font(30 if len(class_name) <= 18 else 25, bold=True)
    draw.text((x, 80), class_name, font=name_font, fill=_CERT_INK)
    draw.text((x, 120), f"{score * 100:.1f}% match",
              font=_load_font(26, bold=True), fill=_CERT_ACCENT)

    y = 172
    for item in ranking:
        colour = _CERT_ACCENT if item["rank"] == 1 else _CERT_INK
        draw.text((x, y), f"{item['rank']}. {item['class']}",
                  font=_load_font(19, bold=item["rank"] == 1), fill=colour)
        draw.text((x + 280, y), f"{item['score'] * 100:.1f}%",
                  font=_load_font(19), fill=_CERT_MUTED)
        y += 34

    caption_font = _load_font(18)
    lines = _wrap(draw, caption, caption_font, width - x - 40)[:3]
    y = max(y + 12, 300)
    for line in lines:
        draw.text((x, y), line, font=caption_font, fill=_CERT_MUTED)
        y += 24

    draw.text((x, height - 52), "confidence breakdown, not a verdict",
              font=_load_font(15), fill=(150, 150, 150))
    return card


# ---------------------------------------------------------------------------
# Consistency evaluation on the Celebrity Faces test split
# ---------------------------------------------------------------------------
def _most_common(series):
    counts = series.value_counts()
    return str(counts.index[0]) if len(counts) else ""


def evaluate_twin_consistency(model, split, class_names, mtcnn=None,
                              device=None, margin=None, seed=None,
                              limit=None, log=print) -> dict:
    """
    Run the full "user photo" pipeline on the Celebrity Faces **test** split.

    This is the honest quantitative counterweight to the fun output: how often
    is the top-1 "twin" actually the person in the photo (i.e. accuracy reached
    through the exact same MTCNN + margin + softmax path a user's upload takes),
    how confident is the model on average, and how much does it beat the
    runner-up.  Returns per-image and per-class DataFrames plus the overall row.
    """
    dev = get_device(device if device is not None else "auto")
    if mtcnn is None:
        mtcnn = build_mtcnn(device=dev)
    idx_to_class = split["idx_to_class"]
    paths = list(split["X_test"])
    labels = list(split["y_test"])
    if limit is not None and 0 < int(limit) < len(paths):
        rng = np.random.default_rng(config.SEED if seed is None else int(seed))
        picks = np.sort(rng.choice(len(paths), size=int(limit), replace=False))
        paths = [paths[i] for i in picks]
        labels = [labels[i] for i in picks]
        log(f"  twin consistency: scoring a {len(paths)}-image sample of the test split")

    rows = []
    for path, label in zip(paths, labels):
        true_class = idx_to_class[int(label)]
        res = analyze_face(path, model, class_names, mtcnn=mtcnn, device=dev,
                           margin=margin)
        ranking = res["ranking"]
        tied = sorted(res["probabilities"].items(), key=lambda kv: kv[1],
                      reverse=True)
        rows.append({
            "path": str(path),
            "true_class": true_class,
            "detected": res["detected"],
            "n_faces": res["n_faces"],
            "top1_class": res["top_class"],
            "top1_score": res["top_score"],
            "top2_class": res["second_class"],
            "top2_score": res["second_score"],
            "true_class_probability": float(res["probabilities"].get(true_class, np.nan)),
            "top1_correct": bool(res["top_class"] == true_class),
            "margin_top1_top2": float(tied[0][1] - tied[1][1]) if len(tied) > 1 else np.nan,
            "caption": res["caption"],
            "band": res["band"],
            "top3": " | ".join(f"{r['class']} {r['score'] * 100:.1f}%"
                               for r in ranking),
        })
    per_image = pd.DataFrame(rows)

    summary_rows = []
    for cls, sub in per_image.groupby("true_class", sort=True):
        summary_rows.append(_consistency_row(cls, sub))
    summary_rows.append(_consistency_row("-- ALL --", per_image))
    summary = pd.DataFrame(summary_rows)
    overall = summary.iloc[-1].to_dict()
    log(f"  twin consistency: top-1 twin is the true identity for "
        f"{overall['Top-1 correct']}/{overall['Images']} test images "
        f"({overall['Top-1 rate'] * 100:.2f}%), mean top-1 confidence "
        f"{overall['Mean top-1 confidence'] * 100:.2f}%")
    return {"per_image": per_image, "summary": summary, "overall": overall}


def _consistency_row(name, sub: pd.DataFrame) -> dict:
    n = int(len(sub))
    correct = int(sub["top1_correct"].sum()) if n else 0
    return {
        "Class": name,
        "Images": n,
        "Detected": int(sub["detected"].sum()) if n else 0,
        "Top-1 correct": correct,
        "Top-1 rate": float(correct / n) if n else float("nan"),
        "Mean top-1 confidence": float(sub["top1_score"].mean()) if n else float("nan"),
        "Mean true-class probability": (float(sub["true_class_probability"].mean())
                                        if n else float("nan")),
        "Mean top1-top2 margin": (float(sub["margin_top1_top2"].mean())
                                  if n else float("nan")),
        "Most frequent twin": _most_common(sub["top1_class"]) if n else "",
    }


# ---------------------------------------------------------------------------
# Demo sampling ("user" photos) + artifact run
# ---------------------------------------------------------------------------
def _pick_test_image(split, class_name, rng) -> str:
    idx = int(split["class_to_idx"][class_name])
    paths = [p for p, label in zip(split["X_test"], split["y_test"])
             if int(label) == idx]
    if not paths:
        paths = [p for p, label in zip(split["X_train"], split["y_train"])
                 if int(label) == idx]
    return str(paths[int(rng.integers(len(paths)))])


def select_demo_samples(seed=None, n_users=None, n_celebrities=None,
                        log=print) -> list[dict]:
    """
    Deterministic demo photos.

    * ``n_users`` photos of **Public Figures** test identities - people outside
      the 11 classes, i.e. the closest available stand-in for "the user uploads
      their own photo";
    * ``n_celebrities`` held-out **Celebrity Faces** test photos as a sanity
      check that the pipeline can return the right twin.
    """
    seed = config.SEED if seed is None else int(seed)
    n_users = config.PHASE5_TWIN_N_USERS if n_users is None else int(n_users)
    n_celebrities = (config.PHASE5_TWIN_N_CELEBRITIES if n_celebrities is None
                     else int(n_celebrities))
    rng = np.random.default_rng(seed)
    samples = []

    celeb_split = data.split_celebrity_faces(seed=seed)
    try:
        pf_split = data.split_public_figures(seed=seed)
    except (FileNotFoundError, OSError):
        pf_split = None
        log("  Public Figures dataset not available - using Celebrity Faces "
            "test images only for the demo")

    if pf_split is not None and n_users > 0:
        classes = list(pf_split["classes"])
        picks = rng.choice(len(classes), size=min(n_users, len(classes)),
                           replace=False)
        for i in picks:
            name = classes[int(i)]
            samples.append({
                "path": _pick_test_image(pf_split, name, rng),
                "true_class": name,
                "kind": "Public Figures test (unseen identity)",
            })

    if n_celebrities > 0:
        classes = list(celeb_split["classes"])
        picks = rng.choice(len(classes), size=min(n_celebrities, len(classes)),
                           replace=False)
        for i in picks:
            name = classes[int(i)]
            samples.append({
                "path": _pick_test_image(celeb_split, name, rng),
                "true_class": name,
                "kind": "Celebrity Faces test (held-out)",
            })
    log(f"  demo photos: {len(samples)} "
        f"({sum(1 for s in samples if s['kind'].startswith('Public'))} unseen "
        f"identities + {sum(1 for s in samples if s['kind'].startswith('Celebrity'))} "
        "celebrity test images)")
    return samples


def _prediction_row(sample, res) -> dict:
    ranking = res["ranking"]
    row = {
        "source": sample["path"],
        "kind": sample["kind"],
        "true_identity": sample["true_class"],
        "detected": res["detected"],
        "n_faces": res["n_faces"],
        "detected_prob": res["selected_prob"],
        "caption": res["caption"],
        "confidence_band": res["band"],
    }
    for i in range(3):
        if i < len(ranking):
            row[f"top{i + 1}_class"] = ranking[i]["class"]
            row[f"top{i + 1}_score"] = ranking[i]["score"]
        else:
            row[f"top{i + 1}_class"] = ""
            row[f"top{i + 1}_score"] = float("nan")
    return row


def _summary_markdown(predictions, consistency, meta) -> str:
    lines = [
        "## Celebrity Twin - demo results",
        "",
        f"Model: `{meta['checkpoint_path']}` "
        f"({meta['num_classes']} classes, head dropout {meta['head_dropout']:g}).",
        "",
        "| Photo | Type | True identity | Top match | Match | Runner-up |",
        "|---|---|---|---|---:|---|",
    ]
    for _, row in predictions.iterrows():
        name = Path(str(row["source"])).name
        lines.append(
            f"| `{name}` | {row['kind']} | {row['true_identity']} | "
            f"{row['top1_class']} | {row['top1_score'] * 100:.1f}% | "
            f"{row['top2_class']} ({row['top2_score'] * 100:.1f}%) |")
    overall = consistency.iloc[-1]
    lines += [
        "",
        "### Is the top match ever the right person?",
        "",
        f"On the {int(overall['Images'])} Celebrity Faces test images the top-1 "
        f"twin equals the true identity for **{int(overall['Top-1 correct'])} "
        f"images ({overall['Top-1 rate'] * 100:.2f}%)**, with mean top-1 "
        f"confidence **{overall['Mean top-1 confidence'] * 100:.2f}%** and a mean "
        f"top1-top2 margin of {overall['Mean top1-top2 margin'] * 100:.2f} "
        "percentage points.  Chance is 9.09% (1 of 11).",
        "",
        "| Class | Images | Top-1 correct | Top-1 rate | Mean top-1 confidence | Most frequent twin |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for _, row in consistency.iterrows():
        lines.append(
            f"| {row['Class']} | {int(row['Images'])} | {int(row['Top-1 correct'])} | "
            f"{row['Top-1 rate'] * 100:.2f}% | "
            f"{row['Mean top-1 confidence'] * 100:.2f}% | "
            f"{row['Most frequent twin']} |")
    return "\n".join(lines) + "\n"


def run_celebrity_twin_demo(phase5_dir=None, device=None, seed=None,
                            n_users=None, n_celebrities=None, output_dir=None,
                            save_outputs=True, margin=None, consistency_limit=None,
                            run_consistency=True, log=print) -> dict:
    """
    Build every artifact of the bonus feature (certificates, rankings, tables).

    Nothing is trained: the saved Phase 5 model and MTCNN detector are used on
    demo photos plus the Celebrity Faces test split.  Returns a dict with
    ``predictions``, ``consistency`` (+``per_image``), ``figures``,
    ``run_info``, ``summary_text`` / ``summary_markdown`` and ``output_dir``.
    """
    seed = config.SEED if seed is None else int(seed)
    set_seed(seed)
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    out_dir = (Path(config.PHASE5_OUTPUT_DIR) / config.PHASE5_TWIN_DIR
               if output_dir is None else Path(output_dir))
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "certificates").mkdir(exist_ok=True)
        (out_dir / "references").mkdir(exist_ok=True)

    model, meta = load_twin_model(phase5_dir=phase5_dir, device=dev)
    log(f"Celebrity Twin: loaded {meta['num_classes']}-class transfer model from "
        f"{meta['checkpoint_path']} on {meta['device']}")
    mtcnn = build_mtcnn(device=dev)
    class_names = list(meta["classes"])
    split = data.split_celebrity_faces(seed=seed)
    if list(split["classes"]) != class_names:
        raise ValueError(
            "The dataset class folders do not match the model's label order: "
            f"{list(split['classes'])} vs {class_names}.")

    # ---- 1) demo photos through the full upload pipeline ------------------
    samples = select_demo_samples(seed=seed, n_users=n_users,
                                  n_celebrities=n_celebrities, log=log)
    rows, certificates, gallery_rows, detection_samples = [], [], [], []
    references = {}
    for sample in samples:
        res = analyze_face(sample["path"], model, class_names, mtcnn=mtcnn,
                           device=dev, margin=margin)
        top_class = res["top_class"]
        if top_class not in references:
            references[top_class] = reference_face(top_class, split=split)
        cert = render_certificate(
            res["face"], references[top_class], top_class, res["top_score"],
            res["caption"], second_class=res["second_class"],
            second_score=res["second_score"],
            num_classes=meta["num_classes"])
        certificates.append(cert)
        rows.append(_prediction_row(sample, res))
        gallery_rows.append({
            "title": (f"true: {sample['true_class']}\n"
                      f"twin: {top_class} ({res['top_score'] * 100:.1f}%)"),
            "probabilities": res["probabilities"],
            "highlight": (sample["true_class"] if sample["true_class"] in
                          [r["class"] for r in res["ranking"]] else None),
        })
        detection_samples.append({
            "original": np.asarray(res["original"], dtype=np.uint8),
            "cropped": np.asarray(res["face"], dtype=np.uint8),
            "box": res["box"],
            "title": (f"true: {sample['true_class']}\n"
                      f"twin: {top_class} ({res['top_score'] * 100:.1f}%)"),
        })
        log(f"  {Path(sample['path']).name}: true {sample['true_class']} -> "
            f"twin {top_class} ({res['top_score'] * 100:.1f}%)")

        if save_outputs:
            safe = _slug(f"{sample['true_class']}_{Path(sample['path']).stem}")
            cert.save(out_dir / "certificates" / f"{safe}.png")
            references[top_class].save(
                out_dir / "references" / f"{_slug(top_class)}.png")

    predictions = pd.DataFrame(rows)

    # ---- 2) honest consistency check on the celebrity test split ---------
    consistency = None
    per_image = None
    if run_consistency:
        cons = evaluate_twin_consistency(
            model, split, class_names, mtcnn=mtcnn, device=dev, margin=margin,
            seed=seed, limit=consistency_limit, log=log)
        consistency, per_image = cons["summary"], cons["per_image"]

    # ---- 3) figures -------------------------------------------------------
    pipeline_fig = viz.plot_face_detection_grid(
        detection_samples, ncols=min(4, max(1, len(detection_samples))),
        title="Celebrity Twin - upload pipeline: input photo -> MTCNN face crop")
    ranking_fig = viz.plot_twin_rankings_grid(
        gallery_rows, ncols=min(3, max(1, len(gallery_rows))),
        title="Celebrity Twin - top-3 match breakdown (softmax over 11 classes)")
    certificate_fig = viz.plot_twin_certificates(
        certificates, titles=[Path(s["path"]).name for s in samples],
        ncols=2, title="Celebrity Twin - shareable Twin Certificates")

    # ---- 4) save ----------------------------------------------------------
    if save_outputs:
        predictions.to_csv(out_dir / "twins_predictions.csv", index=False)
        if consistency is not None:
            consistency.to_csv(out_dir / "twins_consistency.csv", index=False)
            per_image.to_csv(out_dir / "twins_test_predictions.csv", index=False)
        pipeline_fig.savefig(out_dir / "twins_pipeline.png", dpi=150,
                             bbox_inches="tight")
        ranking_fig.savefig(out_dir / "twins_rankings.png", dpi=150,
                            bbox_inches="tight")
        certificate_fig.savefig(out_dir / "certificates.png", dpi=150,
                                bbox_inches="tight")

    overall = (consistency.iloc[-1].to_dict() if consistency is not None else {})
    run_info = {
        "feature": "Celebrity Twin (bonus)",
        "model": _jsonable(meta),
        "reuses": ["Phase 5 transfer_model.pt", "Phase 5 MTCNN detection"],
        "top_k": int(config.PHASE5_TWIN_TOP_K),
        "caption_thresholds": {
            "high": float(config.PHASE5_TWIN_HIGH_CONFIDENCE),
            "medium": float(config.PHASE5_TWIN_MEDIUM_CONFIDENCE),
        },
        "mtcnn": {
            "thresholds": [float(t) for t in config.PHASE5_MTCNN_THRESHOLDS],
            "keep_all": bool(config.PHASE5_MTCNN_KEEP_ALL),
            "margin": float(config.PHASE5_FACE_MARGIN if margin is None else margin),
        },
        "demo_samples": [
            {"path": s["path"], "true_identity": s["true_class"],
             "kind": s["kind"]} for s in samples
        ],
        "consistency": _jsonable(overall),
        "seed": int(seed),
        "device": str(dev),
        "output_dir": str(out_dir),
    }
    summary_text = "\n".join([
        "Celebrity Twin (bonus feature) - summary",
        f"Model                  : {meta['num_classes']}-class Phase 5 transfer model "
        f"(head trained on frozen Phase 3 backbone)",
        f"Checkpoint             : {meta['checkpoint_path']}",
        f"Pipeline               : MTCNN main face -> margin "
        f"{run_info['mtcnn']['margin']:g} crop -> 224x224 -> softmax over "
        f"{meta['num_classes']} classes",
        f"Demo photos            : {len(samples)} "
        f"({sum(1 for s in samples if s['kind'].startswith('Public'))} unseen "
        "Public Figures identities + "
        f"{sum(1 for s in samples if s['kind'].startswith('Celebrity'))} "
        "held-out celebrity test images)",
        f"Caption thresholds     : high >{config.PHASE5_TWIN_HIGH_CONFIDENCE:.0%}, "
        f"medium >={config.PHASE5_TWIN_MEDIUM_CONFIDENCE:.0%}, else low",
    ])
    if overall:
        summary_text += "\n" + "\n".join([
            f"Top-1 twin correct     : {int(overall['Top-1 correct'])}/"
            f"{int(overall['Images'])} Celebrity Faces test images "
            f"({overall['Top-1 rate'] * 100:.2f}%, chance 9.09%)",
            f"Mean top-1 confidence  : "
            f"{overall['Mean top-1 confidence'] * 100:.2f}%",
            f"Mean top1-top2 margin  : "
            f"{overall['Mean top1-top2 margin'] * 100:.2f} pp",
        ])
    if save_outputs:
        summary_text += f"\nOutputs                : {out_dir}"
        summary_md = _summary_markdown(predictions, consistency, meta) \
            if consistency is not None else ""
        (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
        (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
        (out_dir / "run_info.json").write_text(
            json.dumps(_jsonable(run_info), indent=2), encoding="utf-8")

    return {
        "model": model,
        "meta": meta,
        "predictions": predictions,
        "consistency": consistency,
        "consistency_per_image": per_image,
        "figures": {
            "twins_pipeline": pipeline_fig,
            "twins_rankings": ranking_fig,
            "certificates": certificate_fig,
        },
        "certificates": certificates,
        "run_info": run_info,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Gradio app
# ---------------------------------------------------------------------------
def build_demo(phase5_dir=None, device=None, examples=None, share=None):
    """
    Build the Gradio "Celebrity Twin" interface (upload or webcam photo).

    Outputs: the auto-generated verdict, the top-3 probability breakdown, the
    detected face next to the top match, and the Twin Certificate.  ``gradio``
    is imported lazily so the rest of the project works without it.
    """
    try:
        import gradio as gr
    except Exception as exc:                   # pragma: no cover - env dependent
        raise ImportError(
            "gradio is required for the Celebrity Twin app. "
            "Install it with `pip install gradio`.") from exc

    model, meta = load_twin_model(phase5_dir=phase5_dir, device=device)
    class_names = list(meta["classes"])
    num_classes = int(meta["num_classes"])
    model_label = (f"Faces Celebrity - {num_classes}-class transfer model (Phase 5)"
                   if num_classes == 11 else
                   f"{meta.get('source_experiment') or 'transfer model'} - "
                   f"{num_classes}-class model")
    dev = meta["device"]
    mtcnn = build_mtcnn(device=dev)
    split = data.split_celebrity_faces(seed=config.SEED)
    reference_cache = {}

    def _reference(name):
        if name not in reference_cache:
            reference_cache[name] = reference_face(name, split=split)
        return reference_cache[name]

    def celebrity_twin(image):
        if image is None:
            return ("Upload a photo (or use the webcam) to find your celebrity "
                    "twin.", {}, None, None)
        res = analyze_face(image, model, class_names, mtcnn=mtcnn, device=dev)
        if not res["detected"]:
            return ("No face detected - try a clearer, front-facing photo.",
                    {}, None, None)
        reference = _reference(res["top_class"])
        duo = render_side_by_side(res["face"], reference, res["top_class"],
                                  res["top_score"], res["ranking"],
                                  res["caption"])
        cert = render_certificate(res["face"], reference, res["top_class"],
                                  res["top_score"], res["caption"],
                                  second_class=res["second_class"],
                                  second_score=res["second_score"],
                                  num_classes=num_classes,
                                  model_label=model_label)
        verdict = (f"{res['caption']}  "
                   f"({res['top_score'] * 100:.1f}% top match, "
                   f"{res['band']} confidence)")
        return verdict, res["probabilities"], duo, cert

    example_paths = list(examples or [])
    if not example_paths:
        for name in class_names[:3]:
            try:
                example_paths.append(reference_image_path(name, split=split))
            except FileNotFoundError:
                continue

    with gr.Blocks(title="Celebrity Twin") as demo:
        gr.Markdown(
            "# Celebrity Twin\n"
            "Upload **any** photo and see which of the 11 *Faces Celebrity* "
            "identities the Phase 5 transfer model thinks you resemble - with "
            "the full probability breakdown, not just a label.\n\n"
            "The photo goes through the same MTCNN face detection and cropping "
            "as the Phase 5 training data.")
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Your photo", height=330,
                                    sources=["upload", "webcam", "clipboard"])
                button = gr.Button("Find my celebrity twin", variant="primary")
                if example_paths:
                    gr.Examples(examples=[[p] for p in example_paths],
                                inputs=image_in, label="Or try a sample photo")
            with gr.Column(scale=1):
                verdict = gr.Textbox(label="Verdict", lines=3)
                label = gr.Label(num_top_classes=config.PHASE5_TWIN_TOP_K,
                                 label="Match breakdown")
        with gr.Row():
            duo = gr.Image(type="pil", label="Detected face vs top match")
            certificate = gr.Image(type="pil",
                                   label="Twin Certificate (right-click to save)")
        button.click(celebrity_twin, inputs=image_in,
                     outputs=[verdict, label, duo, certificate])
        image_in.submit(celebrity_twin, inputs=image_in,
                        outputs=[verdict, label, duo, certificate])
    demo._twin_launch_share = (config.PHASE5_TWIN_GRADIO_SHARE if share is None
                               else bool(share))
    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_ranking(res, title=""):
    if title:
        print(title)
    print(f"  detected: {res['detected']} | faces: {res['n_faces']}")
    for item in rank_probabilities(res["probabilities"], top_k=11):
        bar = "#" * int(round(item["score"] * 40))
        print(f"  {item['rank']:>2}. {item['class']:<22} "
              f"{item['score'] * 100:5.1f}%  {bar}")
    print()
    print(" ", res["caption"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Bonus - "Celebrity Twin" demo on top of the Phase 5 model')
    parser.add_argument("--phase5-dir", type=str, default=None,
                        help="saved Phase 5 outputs directory (default: outputs/phase5)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="where to write the demo artifacts "
                             "(default: outputs/phase5/celebrity_twin)")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--margin", type=float, default=None,
                        help="MTCNN crop margin (default: config.PHASE5_FACE_MARGIN)")
    parser.add_argument("--users", type=int, default=None,
                        help="unseen 'user' photos in the demo run")
    parser.add_argument("--celebrities", type=int, default=None,
                        help="held-out celebrity test photos in the demo run")
    parser.add_argument("--consistency-limit", type=int, default=None,
                        help="test images scored for the consistency table "
                             "(default: all)")
    parser.add_argument("--no-consistency", action="store_true",
                        help="skip the test-split consistency evaluation")
    parser.add_argument("--no-save", action="store_true", help="do not write outputs")
    parser.add_argument("--image", type=str, default=None,
                        help="score a single image and print the full ranking")
    parser.add_argument("--app", action="store_true",
                        help="launch the Gradio app")
    parser.add_argument("--share", action="store_true",
                        help="with --app: create a public Gradio link")
    args = parser.parse_args(argv)

    if args.image:
        model, meta = load_twin_model(phase5_dir=args.phase5_dir,
                                      device=args.device)
        mtcnn = build_mtcnn(device=meta["device"])
        res = analyze_face(args.image, model, meta["classes"], mtcnn=mtcnn,
                           device=meta["device"], margin=args.margin)
        _print_ranking(res, title=f"Celebrity Twin - {args.image}")
        return res

    if args.app:
        demo = build_demo(phase5_dir=args.phase5_dir, device=args.device,
                          share=args.share)
        demo.launch(share=bool(args.share))
        return demo

    res = run_celebrity_twin_demo(
        phase5_dir=args.phase5_dir, device=args.device,
        n_users=args.users, n_celebrities=args.celebrities,
        output_dir=args.output_dir, save_outputs=not args.no_save,
        margin=args.margin, consistency_limit=args.consistency_limit,
        run_consistency=not args.no_consistency)

    print()
    print(res["summary_text"])
    print()
    print("Demo photos:")
    print(res["predictions"][["kind", "true_identity", "top1_class",
                              "top1_score"]].round(4).to_string(index=False))
    if res["consistency"] is not None:
        print()
        print("Twin consistency on the Celebrity Faces test split:")
        print(res["consistency"].round(4).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
