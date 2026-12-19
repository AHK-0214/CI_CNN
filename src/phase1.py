"""
Phase 1 — Dataset exploration & preparation.

Produces, for both datasets:

* per-class count tables,
* stratified train / validation / test splits,
* figures (count charts and per-class sample grids),
* the exact split indices (``path,label,class,split``) for reproducibility.

Everything here is torch-free, so it can run on a plain Python environment;
the ``DataLoader`` construction lives in :mod:`src.data` and is used later.

Run as a script::

    python -m src.phase1
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, data, viz


def run_phase1(save_outputs: bool = True) -> dict:
    out_dir = Path(config.OUTPUT_DIR)
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ---- count tables ----------------------------------------------------
    pf_counts = data.count_public_figures()
    cf_counts = data.count_celebrity_faces()

    # ---- splits ----------------------------------------------------------
    pf = data.split_public_figures()
    cf = data.split_celebrity_faces()

    # ---- per-class split summaries --------------------------------------
    pf_summary = pd.DataFrame({
        "Train":      data.split_summary(pf["X_train"], pf["y_train"], pf["idx_to_class"], pf["classes"]),
        "Validation": data.split_summary(pf["X_val"],   pf["y_val"],   pf["idx_to_class"], pf["classes"]),
        "Test":       data.split_summary(pf["X_test"],  pf["y_test"],  pf["idx_to_class"], pf["classes"]),
    })
    pf_summary.index.name = "Class (Public Figures)"

    cf_summary = pd.DataFrame({
        "Train":      data.split_summary(cf["X_train"], cf["y_train"], cf["idx_to_class"], cf["classes"]),
        "Validation": data.split_summary(cf["X_val"],   cf["y_val"],   cf["idx_to_class"], cf["classes"]),
        "Test":       data.split_summary(cf["X_test"],  cf["y_test"],  cf["idx_to_class"], cf["classes"]),
    })
    cf_summary.index.name = "Class (Celebrity Faces)"

    overall = pd.DataFrame([
        ["Public Figures",  len(pf["classes"]), len(pf["X_train"]), len(pf["X_val"]), len(pf["X_test"])],
        ["Celebrity Faces", len(cf["classes"]), len(cf["X_train"]), len(cf["X_val"]), len(cf["X_test"])],
    ], columns=["Dataset", "#Classes", "Train", "Validation", "Test"])
    overall["Total"] = overall[["Train", "Validation", "Test"]].sum(axis=1)

    # ---- figures ---------------------------------------------------------
    figures = {}
    figures["pf_counts"] = viz.plot_counts_bar(
        list(pf_counts.iloc[:-1, 0]),
        {"Train": pf_counts.iloc[:-1, 1].tolist(), "Test": pf_counts.iloc[:-1, 2].tolist()},
        "Public Figures - images per class (train vs test)")

    pf_by_class = {
        cls: data.list_images(Path(config.PUBLIC_FIGURES_DIR) / cls / "train")
           + data.list_images(Path(config.PUBLIC_FIGURES_DIR) / cls / "test")
        for cls in pf["classes"]
    }
    figures["pf_samples"] = viz.plot_class_samples(
        pf_by_class, samples_per_class=4, classes_per_fig=10,
        title="Public Figures - sample images per class")

    cf_by_class = {c: data.list_images(Path(config.CELEBRITY_FACES_DIR) / c)
                   for c in cf["classes"]}
    figures["cf_samples"] = viz.plot_class_samples(
        cf_by_class, samples_per_class=5, classes_per_fig=11,
        title="Celebrity Faces - sample images per class")

    # ---- save ------------------------------------------------------------
    if save_outputs:
        pf_counts.to_csv(out_dir / "01_public_figures_counts.csv")
        cf_counts.to_csv(out_dir / "02_celebrity_faces_counts.csv")
        pf_summary.to_csv(out_dir / "03_public_figures_split_summary.csv")
        cf_summary.to_csv(out_dir / "04_celebrity_faces_split_summary.csv")
        overall.to_csv(out_dir / "05_overall_summary.csv", index=False)

        for name, figs in figures.items():
            figs = figs if isinstance(figs, list) else [figs]
            for i, fig in enumerate(figs):
                suffix = f"_{i}" if len(figs) > 1 else ""
                fig.savefig(out_dir / f"{name}{suffix}.png", dpi=150, bbox_inches="tight")

        data.save_split_csv(pf["X_train"], pf["y_train"], pf["idx_to_class"], "train", out_dir / "public_figures_train.csv")
        data.save_split_csv(pf["X_val"],   pf["y_val"],   pf["idx_to_class"], "val",   out_dir / "public_figures_val.csv")
        data.save_split_csv(pf["X_test"],  pf["y_test"],  pf["idx_to_class"], "test",  out_dir / "public_figures_test.csv")
        data.save_split_csv(cf["X_train"], cf["y_train"], cf["idx_to_class"], "train", out_dir / "celebrity_faces_train.csv")
        data.save_split_csv(cf["X_val"],   cf["y_val"],   cf["idx_to_class"], "val",   out_dir / "celebrity_faces_val.csv")
        data.save_split_csv(cf["X_test"],  cf["y_test"],  cf["idx_to_class"], "test",  out_dir / "celebrity_faces_test.csv")

    return {
        "pf_counts": pf_counts, "cf_counts": cf_counts,
        "pf_summary": pf_summary, "cf_summary": cf_summary, "overall": overall,
        "pf_split": pf, "cf_split": cf,
        "figures": figures,
        "output_dir": str(out_dir),
    }


if __name__ == "__main__":
    res = run_phase1(save_outputs=True)
    print("Phase 1 finished. Outputs written to:", res["output_dir"])
    print(res["overall"].to_string(index=False))
