# CI_CNN — Face Recognition with CNNs

Implementation for the Computational Intelligence course (Ferdowsi University of Mashhad):
designing, training and evaluating convolutional neural networks to recognise a person's
identity from face images.

Project logic is kept in `src/` as Python modules; the notebook in `notebooks/` only
clones/pulls the GitHub repo and runs these modules, so the `.ipynb` file itself doesn't
need frequent edits on Colab (the same pattern as the CI_Clustering project).

## Structure

```
src/
  config.py    # seed, dataset paths, split ratios, loader settings, Phase 2 hyperparameters
  data.py      # dataset exploration, train/val/test splitting, DataLoader construction
  model.py     # BaselineCNN (Phase 2) — from-scratch CNN, < 1M trainable parameters
  viz.py       # plots: sample grids, count charts, training curves, confusion matrix, ROC, predictions
  phase1.py    # Phase 1 — dataset exploration & preparation
  phase2.py    # Phase 2 — baseline CNN: training, test evaluation & analysis outputs
notebooks/
  project_colab.ipynb   # clones the repo and runs the phases on Colab
data/          # datasets (not in git - ~366 MB)
docs/          # assignment PDF and reports
outputs/       # each phase's output (not in git): outputs/phase1, outputs/phase2
```

## Datasets

Two independent datasets are used:

* `data/Public Figures` - **50** identities, layout `<person>/{train,test}/`
  (350 train + 80 test images per person → 21,500 images).
* `data/Celebrity Faces` - **11** celebrities (different people from the 50 above),
  layout `<celebrity>/` with **no predefined split**
  (10 classes × 100 + 1 class × 200 → 1,200 images).

The data is large and is **not** stored in git. On Colab it is provided separately —
see the data cell in `notebooks/project_colab.ipynb`.

## Seed

`SEED` in `src/config.py` is used everywhere (splits, model initialisation, training)
so every result is reproducible.

## Running

```bash
pip install -r requirements.txt
python -m src.phase1
python -m src.phase2          # requires PyTorch; trains the baseline CNN
```

Phase 1 outputs (tables as `.csv`, figures as `.png`, split indices as `.csv`) are written to
`outputs/phase1/`.

Phase 2 outputs (training history & curves, best model checkpoint, test metrics, confusion
matrix, ROC curves, sample predictions) are written to `outputs/phase2/`. The default run is
15 epochs on Public Figures with Adam (`lr = 1e-3`, `batch_size = 32`); use a GPU runtime on
Colab (CPU training is much slower). Re-running `python -m src.phase2` resumes from
`outputs/phase2/last_checkpoint.pt` when the hyperparameters match; pass `--no-resume` to
train from scratch.

Or on Colab: open `notebooks/project_colab.ipynb`, which clones the repo, installs the
requirements, prepares the data and runs the phases.

## Phase 2 baseline at a glance

* `BaselineCNN`: 7 convolution layers (3×3, ReLU) in 4 blocks with 2×2 max-pooling, global
  average pooling and a linear classifier (50 classes) — **595,026 trainable parameters**
  (< 1,000,000 limit), trained from scratch (no pretrained weights):
  7 conv layers = **582,176** (581,472 weights + 704 biases) + Linear 256→50 = **12,850**
  (12,800 weights + 50 biases). Per-layer table is saved to `outputs/phase2/architecture.txt`.
* Deliberately **no** data augmentation, dropout, weight decay or BatchNorm, so later phases
  have a clean baseline to improve against.
* Best checkpoint = highest validation accuracy (ties broken by lower validation loss).

## Phases

| Phase | Topic | Points |
|-------|-------|--------|
| 1 | Dataset exploration & preparation | 2 |
| 2 | CNN baseline — design & training | 25 |
| 3 | Model improvement & hyperparameter tuning | 20 |
| 4 | Model interpretation | 10 |
| 5 | Transfer Learning & face detection | 30 |
