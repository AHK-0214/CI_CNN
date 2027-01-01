"""
Bonus experiment — partial fine-tuning of the transferred model.

Phase 5 transfers the Phase 3 winner to the 11-class Celebrity Faces dataset by
**freezing** the whole backbone and training only a new classifier head
(linear probing).  This bonus module goes one step further: the last
convolutional block(s) of the backbone are **unfrozen** and fine-tuned together
with the new head on the Celebrity Faces train split.

Why this should help
--------------------
The frozen backbone's 256-d GAP features were learned on 50 *different*
identities in a different image style (tight crops), so they transfer only
weakly (33.33 % test accuracy on the original images).  Fine-tuning the last
convolutional block lets the highest-level features adapt to the new
identities/framing while the earlier, more generic edge/texture layers stay
frozen — the standard discriminative-learning-rate fine-tuning recipe
(Yosinski et al. 2014; the same idea as torchvision / fastai fine-tuning).

The experiment is a small **sweep over how much of the backbone to unfreeze**
(``config.PHASE5_FT_VARIANTS``), which answers the natural follow-up question
"how much fine-tuning is worth it?":

* ``ft_last1`` — last conv block + head trainable (≈ 298 k params),
* ``ft_last2`` — last two conv blocks + head trainable (≈ 520 k params).

Everything else is identical to Phase 5 (source checkpoint, split seed 429,
metrics), so every row of the comparison table is fair:

* ``Frozen backbone`` — the saved Phase 5 result (head only, no fine-tuning),
* each fine-tuned variant on the **original** test images,
* each fine-tuned variant on the **MTCNN-processed** test images.

Outputs are written to ``outputs/phase5/finetune/``::

    <variant>/                              one directory per sweep variant
        training_history.csv / training_curves.png / best_model.pt / last_checkpoint.pt
        finetuned_model.pt                  full fine-tuned model
        original/ processed/                test evaluation artifacts (same set as Phase 5)
        run_info.json / summary.txt
    comparison.csv / comparison.png          frozen vs every fine-tuned variant
    run_info.json / summary.txt              sweep-level settings

Run as a script::

    python -m src.finetune                 # needs the cached Phase 5 outputs
    python -m src.finetune --no-resume     # retrain every variant from scratch
    python -m src.finetune --variants ft_last2   # only one variant
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from . import config, data, viz
from .engine import evaluate_model_on_test, fit_model, get_device, set_seed
from .model import ImprovedCNN, count_parameters, model_summary_text
from .phase5 import _jsonable, _metrics_dict, load_source_model, map_split_to_dir


# Metrics in the frozen-vs-fine-tuned comparison table.
COMPARISON_METRICS = [
    "Accuracy",
    "Precision (macro)",
    "Recall (macro)",
    "F1-score (macro)",
    "AUC (macro, one-vs-rest)",
    "Top-5 accuracy",
]


# ---------------------------------------------------------------------------
# Backbone block handling
# ---------------------------------------------------------------------------
def backbone_block_ranges(model) -> list[tuple[int, int]]:
    """
    Index ranges ``(start, end)`` (inclusive) of the conv blocks inside
    ``model.features`` — each block ends at its ``MaxPool2d`` (plus a trailing
    ``Dropout2d`` when the model has dropout > 0).
    """
    layers = list(model.features.children())
    ranges: list[tuple[int, int]] = []
    start = 0
    i = 0
    n = len(layers)
    while i < n:
        if isinstance(layers[i], (nn.MaxPool2d, nn.Dropout2d)):
            end = i
            # merge consecutive MaxPool2d + Dropout2d into the same block
            while end + 1 < n and isinstance(layers[end + 1],
                                             (nn.MaxPool2d, nn.Dropout2d)):
                end += 1
            ranges.append((start, end))
            start = end + 1
            i = end + 1
        else:
            i += 1
    if start < n:  # trailing layers without a pool (should not happen)
        ranges.append((start, n - 1))
    return ranges


def unfreeze_last_blocks(model, n_blocks: int = 1, log=print) -> list[str]:
    """
    Unfreeze the last *n_blocks* conv blocks of ``model.features`` (the head is
    always trainable).  Returns the names of the unfrozen layer ranges.
    """
    ranges = backbone_block_ranges(model)
    n_blocks = max(1, min(int(n_blocks), len(ranges)))
    unfrozen = []
    for start, end in ranges[-n_blocks:]:
        for i in range(start, end + 1):
            for param in model.features[i].parameters():
                param.requires_grad = True
        unfrozen.append(f"features[{start}:{end + 1}]")
    log(f"  unfroze the last {n_blocks} conv block(s): {', '.join(unfrozen)}")
    return unfrozen


def build_finetune_model(source_model, num_classes, dropout, device,
                         unfreeze_blocks=None, log=print):
    """
    Fresh transfer model: the source backbone weights, a new (untrained) head,
    and only the last ``unfreeze_blocks`` conv blocks left trainable.
    """
    unfreeze_blocks = (config.PHASE5_FT_UNFREEZE_BLOCKS if unfreeze_blocks is None
                       else int(unfreeze_blocks))
    source_dropout = float(getattr(source_model, "dropout", 0.0))
    model = ImprovedCNN(num_classes=int(num_classes), dropout=source_dropout)
    model.features.load_state_dict(source_model.features.state_dict())
    # everything frozen first ...
    for param in model.features.parameters():
        param.requires_grad = False
    head: list = []
    if float(dropout) > 0.0:
        head.append(nn.Dropout(p=float(dropout)))
    head.append(nn.Linear(256, int(num_classes)))
    model.classifier = nn.Sequential(*head)
    model.num_classes = int(num_classes)
    model.to(device)
    unfreeze_last_blocks(model, unfreeze_blocks, log=log)
    return model


def _param_groups(model):
    """Discriminative LRs: lower LR for the unfrozen conv layers, base LR for the head."""
    head_params = list(model.classifier.parameters())
    conv_params = [p for p in model.features.parameters() if p.requires_grad]
    return [
        {"params": conv_params, "lr": config.PHASE5_FT_LR},
        {"params": head_params, "lr": config.PHASE5_FT_HEAD_LR},
    ]


# ---------------------------------------------------------------------------
# Training one variant
# ---------------------------------------------------------------------------
def train_finetune_model(source_model, split, device, *, unfreeze_blocks=None,
                         epochs=None, batch_size=None, weight_decay=None,
                         dropout=None, augment=None, early_stopping=None,
                         resume=True, save_dir=None, seed=None, log=print):
    """
    Fine-tune the unfrozen conv block(s) + new head end-to-end on the train
    split.  Unlike the frozen-head stage the backbone changes, so features
    cannot be pre-extracted — every epoch runs real images through the model.
    """
    unfreeze_blocks = (config.PHASE5_FT_UNFREEZE_BLOCKS if unfreeze_blocks is None
                       else int(unfreeze_blocks))
    epochs = config.PHASE5_FT_EPOCHS if epochs is None else int(epochs)
    batch_size = (config.PHASE5_FT_BATCH_SIZE if batch_size is None
                  else int(batch_size))
    weight_decay = (config.PHASE5_FT_WEIGHT_DECAY if weight_decay is None
                    else float(weight_decay))
    dropout = config.PHASE5_FT_DROPOUT if dropout is None else float(dropout)
    augment = config.PHASE5_FT_AUGMENT if augment is None else bool(augment)
    seed = config.SEED if seed is None else int(seed)
    if early_stopping is None:
        early_stopping = dict(config.PHASE5_FT_EARLY_STOPPING)

    set_seed(seed)
    train_loader, val_loader, _ = data.build_loaders(
        split, batch_size=batch_size, augment=augment)

    model = build_finetune_model(source_model, len(split["classes"]), dropout,
                                 device, unfreeze_blocks=unfreeze_blocks, log=log)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(_param_groups(model),
                                 weight_decay=float(weight_decay))
    run_meta = {
        "phase": "phase5_finetune_bonus",
        "optimizer": "adam (discriminative lrs)",
        "lr_backbone": config.PHASE5_FT_LR,
        "lr_head": config.PHASE5_FT_HEAD_LR,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "augment": bool(augment),
        "unfreeze_blocks": int(unfreeze_blocks),
        "num_classes": int(len(split["classes"])),
        "seed": int(seed),
    }
    resume_keys = ("lr_backbone", "lr_head", "batch_size", "weight_decay",
                   "dropout", "augment", "unfreeze_blocks", "num_classes", "seed")
    save_dir = Path(save_dir) if save_dir is not None else None
    fit = fit_model(model, train_loader, val_loader, criterion, optimizer, device,
                    epochs, run_meta=run_meta, resume_keys=resume_keys,
                    resume=resume, save_dir=save_dir,
                    early_stopping=early_stopping, log=log)
    return model, fit, run_meta


# ---------------------------------------------------------------------------
# Comparison with the frozen Phase 5 result
# ---------------------------------------------------------------------------
def _load_frozen_run_info(phase5_dir) -> dict:
    """Saved Phase 5 ``run_info.json`` (contains the frozen-backbone results)."""
    path = Path(phase5_dir) / "run_info.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved Phase 5 run_info.json not found: {path}. "
            "Run `python -m src.phase5` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _row_from_info(label, section) -> dict:
    vals = section.get("metrics", {}) or {}
    row = {"Variant": label, "Test loss": float(section["loss"]),
           "Test accuracy": float(section["accuracy"])}
    for metric in COMPARISON_METRICS:
        row[metric] = float(vals.get(metric, float("nan")))
    return row


def comparison_figure(comparison: pd.DataFrame):
    """Two panels: test accuracy and macro-F1 for every row of the comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    labels = comparison["Variant"].tolist()
    y = np.arange(len(labels))[::-1]
    colors = ["#8c8c8c" if "Frozen" in lb else "#1f77b4" for lb in labels]

    for k, (ax, column, title) in enumerate((
            (axes[0], "Test accuracy", "Test accuracy"),
            (axes[1], "F1-score (macro)", "Macro F1-score"))):
        vals = comparison[column].to_numpy(dtype=float)
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8)
        chance = 1.0 / 11.0
        ax.axvline(chance, color="grey", linestyle="--", linewidth=1,
                   label=f"chance ({chance * 100:.1f}%)")
        ax.set_xlim(0, 1.0)
        ax.set_title(title)
        ax.set_xlabel("score")
        if k == 0:
            ax.legend(loc="lower right", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    fig.suptitle("Bonus: frozen-backbone transfer vs partial fine-tuning "
                 "(Celebrity Faces test)")
    fig.tight_layout()
    return fig


def comparison_markdown(comparison) -> str:
    """
    Ready-to-paste Markdown table for the report (same row/column layout as the
    bonus results table in ``docs/report.md``).
    """
    header = ("| Variant | Test set | Test loss | Accuracy | Macro F1 | Macro AUC | Top-5 |\n"
              "|---|---|---:|---:|---:|---:|---:|\n")
    lines = []
    for _, row in comparison.iterrows():
        label = str(row["Variant"])
        test_set = "MTCNN" if "(MTCNN)" in label else "original"
        variant = label.replace(" (MTCNN)", "").replace(" (original)", "")
        if variant.startswith("Frozen backbone"):
            variant = "Frozen backbone (Phase 5)"
        lines.append(
            f"| {variant} | {test_set} | {row['Test loss']:.4f} | "
            f"{row['Test accuracy'] * 100:.2f} % | {row['F1-score (macro)']:.4f} | "
            f"{row['AUC (macro, one-vs-rest)']:.4f} | "
            f"{row['Top-5 accuracy'] * 100:.2f} % |")
    return header + "\n".join(lines) + "\n"


def _summary_text(run_info, comparison) -> str:
    lines = [
        "Bonus - partial fine-tuning of the transferred model (sweep)",
        "Frozen reference       : Phase 5 head-only transfer "
        f"(original {run_info['frozen_reference']['original_test_accuracy'] * 100:.2f}% | "
        f"MTCNN {run_info['frozen_reference']['processed_test_accuracy'] * 100:.2f}%)",
    ]
    for variant in run_info["variants"]:
        lines.append(
            f"{variant['name']:<22}: unfrozen blocks {variant['unfreeze_blocks']}"
            f"/{variant['total_blocks']}, trainable {variant['trainable_params']:,}, "
            f"best epoch {variant['best_epoch']}, "
            f"val acc {variant['best_val_acc'] * 100:.2f}%")
    lines.append(
        f"Fine-tuning recipe     : adam, lr backbone {run_info['lr_backbone']:g} / "
        f"head {run_info['lr_head']:g}, batch {run_info['batch_size']}, "
        f"weight decay {run_info['weight_decay']:g}, dropout {run_info['dropout']:g}, "
        f"augment {run_info['augment']}, max {run_info['epochs']} epochs "
        f"(early stopping: {run_info['early_stopping']})")
    lines.append("")
    for _, row in comparison.iterrows():
        lines.append(f"{row['Variant']:<44}: loss {row['Test loss']:.4f} | "
                     f"acc {row['Test accuracy'] * 100:.2f}% | "
                     f"F1 {row['F1-score (macro)']:.4f} | "
                     f"AUC {row['AUC (macro, one-vs-rest)']:.4f} | "
                     f"top-5 {row['Top-5 accuracy'] * 100:.2f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def run_finetune_sweep(phase3_dir=None, phase5_dir=None, device=None, seed=None,
                       variants=None, epochs=None, batch_size=None, dropout=None,
                       augment=None, processed_dir=None, save_outputs=True,
                       resume=True, skip_detection_eval=False, log=print) -> dict:
    """
    Fine-tune the last conv block(s) + head for every variant and compare with
    the saved frozen-backbone Phase 5 result on the identical split.

    Returns a dict with ``variants`` (per-variant results), ``comparison`` and
    the sweep-level ``figures`` / ``run_info`` / ``summary_text`` / ``output_dir``.
    """
    seed = config.SEED if seed is None else int(seed)
    set_seed(seed)
    dev = get_device(config.PHASE5_DEVICE if device is None else device)
    p5_dir = Path(config.PHASE5_OUTPUT_DIR if phase5_dir is None else phase5_dir)
    out_dir = p5_dir / config.PHASE5_FT_DIR
    processed_dir = Path(config.PHASE5_FACE_DIR if processed_dir is None
                         else processed_dir)
    variants = [dict(v) for v in (config.PHASE5_FT_VARIANTS if variants is None
                                  else variants)]
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    frozen_info = _load_frozen_run_info(p5_dir)
    frozen_orig = float(frozen_info["original_test"]["accuracy"])
    frozen_proc = float(frozen_info["processed_test"]["accuracy"])
    log(f"Bonus fine-tuning: frozen-backbone reference "
        f"(original {frozen_orig * 100:.2f}% | MTCNN {frozen_proc * 100:.2f}%)")

    # ---- 1) data: identical splits to Phase 5 (same seed, same mapping) ----
    orig_root = Path(config.CELEBRITY_FACES_DIR)
    if not orig_root.is_dir():
        raise FileNotFoundError(
            f"Celebrity Faces dataset not found at {orig_root!r}.")
    split_original = data.split_celebrity_faces(seed=seed, root=orig_root)
    class_names = list(split_original["classes"])
    split_processed = None
    if not skip_detection_eval:
        split_processed = map_split_to_dir(split_original, processed_dir)
    log(f"  split: {len(split_original['X_train'])} train / "
        f"{len(split_original['X_val'])} val / "
        f"{len(split_original['X_test'])} test (identical for processed)")

    criterion = nn.CrossEntropyLoss()
    _, _, test_loader_orig = data.build_loaders(
        split_original, batch_size=config.BATCH_SIZE, augment=False)
    test_loader_proc = None
    if split_processed is not None:
        _, _, test_loader_proc = data.build_loaders(
            split_processed, batch_size=config.BATCH_SIZE, augment=False)

    # ---- 2) fine-tune every variant ---------------------------------------
    source_model, source_meta = load_source_model(phase3_dir=phase3_dir, device=dev)
    results = {}
    variant_infos = []
    for variant in variants:
        name = str(variant.get("name", f"ft_last{variant.get('unfreeze_blocks', 1)}"))
        blocks = int(variant.get("unfreeze_blocks", 1))
        variant_dir = out_dir / name
        log(f"  --- variant {name}: unfreezing the last {blocks} conv block(s) ---")
        t0 = time.time()
        model, fit, run_meta = train_finetune_model(
            source_model, split_original, dev, unfreeze_blocks=blocks,
            epochs=epochs, batch_size=batch_size, dropout=dropout,
            augment=augment, resume=resume,
            save_dir=(variant_dir if save_outputs else None), seed=seed, log=log)
        log(f"  {name}: fine-tuning finished in {(time.time() - t0) / 60:.1f} min "
            f"(best epoch {fit['best_epoch']}, "
            f"val acc {fit['best_val_acc'] * 100:.2f}%)")

        original_eval, original_figs = evaluate_model_on_test(
            model, test_loader_orig, criterion, dev, class_names,
            paths=split_original["X_test"], seed=seed,
            title_prefix=f"Fine-tuned CNN ({name}, original)",
            test_title=f"Celebrity Faces original test (fine-tuned {name})",
            out_dir=(variant_dir / "original") if save_outputs else None,
            reference_root=config.CELEBRITY_FACES_DIR, reference_split=None)
        processed_eval, processed_figs = None, {}
        if test_loader_proc is not None:
            processed_eval, processed_figs = evaluate_model_on_test(
                model, test_loader_proc, criterion, dev, class_names,
                paths=split_processed["X_test"], seed=seed,
                title_prefix=f"Fine-tuned CNN ({name}, MTCNN)",
                test_title=f"Celebrity Faces MTCNN test (fine-tuned {name})",
                out_dir=(variant_dir / "processed") if save_outputs else None,
                reference_root=config.PHASE5_FACE_DIR, reference_split=None)

        trainable = int(count_parameters(model, trainable_only=True))
        total = int(count_parameters(model, trainable_only=False))
        info = {
            "name": name,
            "unfreeze_blocks": blocks,
            "total_blocks": int(len(backbone_block_ranges(model))),
            "trainable_params": trainable,
            "total_params": total,
            "best_epoch": int(fit["best_epoch"]),
            "best_val_acc": float(fit["best_val_acc"]),
            "best_val_loss": float(fit["best_val_loss"]),
            "stopped_early": bool(fit.get("stopped_early", False)),
            "stopped_epoch": fit.get("stopped_epoch"),
            "original_test": {"loss": float(original_eval["test_loss"]),
                              "accuracy": float(original_eval["test_acc"]),
                              "metrics": _jsonable(_metrics_dict(original_eval["metrics"]))},
            "processed_test": (None if processed_eval is None else
                               {"loss": float(processed_eval["test_loss"]),
                                "accuracy": float(processed_eval["test_acc"]),
                                "metrics": _jsonable(_metrics_dict(processed_eval["metrics"]))}),
            "training": _jsonable(run_meta),
            "output_dir": str(variant_dir),
        }
        variant_infos.append(info)
        results[name] = {
            "model": model, "fit": fit, "run_info": info,
            "original_eval": original_eval, "processed_eval": processed_eval,
            "metrics_original": original_eval["metrics"],
            "metrics_processed": (processed_eval or {}).get("metrics"),
            "per_class_original": original_eval["per_class"],
            "per_class_processed": (processed_eval or {}).get("per_class"),
            "top_confusions_original": original_eval["top_confusions"],
            "top_confusions_processed": (processed_eval or {}).get("top_confusions"),
            "figures": {
                "original_confusion_matrix": original_figs.get("confusion_matrix"),
                "original_roc_curves": original_figs.get("roc_curves"),
                "original_sample_predictions": original_figs.get("sample_predictions"),
                "processed_confusion_matrix": processed_figs.get("confusion_matrix"),
                "processed_roc_curves": processed_figs.get("roc_curves"),
                "processed_sample_predictions": processed_figs.get("sample_predictions"),
            },
            "output_dir": str(variant_dir),
        }

        if save_outputs:
            torch.save({"model_state_dict": model.state_dict(),
                        "config": _jsonable(info)},
                       variant_dir / "finetuned_model.pt")
            (variant_dir / "architecture.txt").write_text(
                model_summary_text(model), encoding="utf-8")
            curves_fig = viz.plot_training_curves(
                fit["history"],
                title=f"Bonus: fine-tuning curves - {name} "
                      f"(last {blocks} conv block(s) + head)")
            curves_fig.savefig(variant_dir / "training_curves.png", dpi=150,
                               bbox_inches="tight")
            plt.close(curves_fig)
            (variant_dir / "run_info.json").write_text(
                json.dumps(_jsonable(info), indent=2), encoding="utf-8")
            (variant_dir / "summary.txt").write_text(
                "\n".join([
                    f"Bonus - partial fine-tuning variant {name}",
                    f"Unfrozen conv blocks : {blocks} of {info['total_blocks']}",
                    f"Trainable parameters : {trainable:,} of {total:,}",
                    f"LR backbone / head   : {config.PHASE5_FT_LR:g} / "
                    f"{config.PHASE5_FT_HEAD_LR:g}",
                    f"Best epoch           : {info['best_epoch']} | val loss "
                    f"{info['best_val_loss']:.4f} | val acc "
                    f"{info['best_val_acc'] * 100:.2f}%",
                    f"Original test        : loss "
                    f"{info['original_test']['loss']:.4f} | acc "
                    f"{info['original_test']['accuracy'] * 100:.2f}%",
                    (f"MTCNN-processed test : loss "
                     f"{info['processed_test']['loss']:.4f} | acc "
                     f"{info['processed_test']['accuracy'] * 100:.2f}%"
                     if info["processed_test"] else "MTCNN-processed test : not evaluated"),
                    f"Outputs              : {variant_dir}",
                ]), encoding="utf-8")

    # ---- 3) frozen vs every fine-tuned variant ----------------------------
    rows = [
        _row_from_info("Frozen backbone (original)", frozen_info["original_test"]),
        _row_from_info("Frozen backbone (MTCNN)", frozen_info["processed_test"]),
    ]
    for info in variant_infos:
        rows.append(_row_from_info(f"{info['name']} (original)",
                                   info["original_test"]))
        if info["processed_test"] is not None:
            rows.append(_row_from_info(f"{info['name']} (MTCNN)",
                                       info["processed_test"]))
    comparison = pd.DataFrame(rows)
    fig = comparison_figure(comparison)

    run_info = {
        "phase": "phase5_finetune_bonus",
        "source_model": _jsonable(source_meta),
        "variants": variant_infos,
        "epochs": int(epochs if epochs is not None else config.PHASE5_FT_EPOCHS),
        "batch_size": int(batch_size if batch_size is not None
                          else config.PHASE5_FT_BATCH_SIZE),
        "weight_decay": float(config.PHASE5_FT_WEIGHT_DECAY),
        "dropout": float(dropout if dropout is not None
                         else config.PHASE5_FT_DROPOUT),
        "augment": bool(config.PHASE5_FT_AUGMENT if augment is None else augment),
        "lr_backbone": config.PHASE5_FT_LR,
        "lr_head": config.PHASE5_FT_HEAD_LR,
        "early_stopping": dict(config.PHASE5_FT_EARLY_STOPPING),
        "frozen_reference": {"original_test_accuracy": frozen_orig,
                             "processed_test_accuracy": frozen_proc},
        "comparison": comparison.to_dict(orient="records"),
        "seed": int(seed),
        "device": str(dev),
        "output_dir": str(out_dir),
    }
    summary_text = _summary_text(run_info, comparison)

    if save_outputs:
        comparison.to_csv(out_dir / "comparison.csv", index=False)
        (out_dir / "comparison.md").write_text(comparison_markdown(comparison),
                                               encoding="utf-8")
        fig.savefig(out_dir / "comparison.png", dpi=150, bbox_inches="tight")
        (out_dir / "run_info.json").write_text(
            json.dumps(_jsonable(run_info), indent=2), encoding="utf-8")
        (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

    for res in results.values():
        for f in res["figures"].values():
            if f is not None:
                plt.close(f)
    plt.close(fig)

    return {
        "variants": results,
        "variant_order": [info["name"] for info in variant_infos],
        "split_original": split_original,
        "split_processed": split_processed,
        "comparison": comparison,
        "figures": {"comparison": fig},
        "run_info": run_info,
        "summary_text": summary_text,
        "output_dir": str(out_dir),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Bonus - partial fine-tuning of the Phase 5 transfer model")
    parser.add_argument("--phase3-dir", type=str, default=None,
                        help="saved Phase 3 outputs directory (source model)")
    parser.add_argument("--phase5-dir", type=str, default=None,
                        help="saved Phase 5 outputs directory (default: outputs/phase5)")
    parser.add_argument("--processed-dir", type=str, default=None,
                        help="MTCNN-processed dataset directory")
    parser.add_argument("--device", type=str, default=None,
                        help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--epochs", type=int, default=None,
                        help="max fine-tuning epochs per variant")
    parser.add_argument("--variants", type=str, nargs="*", default=None,
                        help="variant names from config.PHASE5_FT_VARIANTS "
                             "(default: all)")
    parser.add_argument("--no-resume", action="store_true",
                        help="retrain from scratch instead of resuming")
    parser.add_argument("--no-save", action="store_true", help="do not write outputs")
    parser.add_argument("--skip-processed", action="store_true",
                        help="skip evaluation on the MTCNN-processed test set")
    args = parser.parse_args(argv)

    variants = config.PHASE5_FT_VARIANTS
    if args.variants:
        wanted = {v.lower() for v in args.variants}
        variants = [v for v in config.PHASE5_FT_VARIANTS
                    if v["name"].lower() in wanted]
        if not variants:
            parser.error(f"unknown variant(s); choose from "
                         f"{[v['name'] for v in config.PHASE5_FT_VARIANTS]}")

    res = run_finetune_sweep(
        phase3_dir=args.phase3_dir, phase5_dir=args.phase5_dir,
        processed_dir=args.processed_dir, device=args.device,
        variants=variants, epochs=args.epochs, resume=not args.no_resume,
        save_outputs=not args.no_save,
        skip_detection_eval=args.skip_processed)

    print()
    print(res["summary_text"])
    print()
    print("Frozen vs fine-tuned comparison:")
    print(res["comparison"].round(4).to_string(index=False))
    print()
    print("Outputs written to:", res["output_dir"])


if __name__ == "__main__":
    main()
