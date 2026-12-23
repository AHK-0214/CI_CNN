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
  config.py    # seed, paths, split ratios, loader settings, Phase 2 & 3 settings + tuning grid
  data.py      # dataset exploration, train/val/test splitting, DataLoader + augmentation transforms
  model.py     # BaselineCNN (Phase 2) + ImprovedCNN (Phase 3) — from-scratch CNNs, < 1M params
  engine.py    # shared training loop, resume/checkpoint logic, metrics, test evaluation & artifacts
  viz.py       # plots: sample grids, count charts, training curves, tuning chart, CM, ROC, predictions
  phase1.py    # Phase 1 — dataset exploration & preparation
  phase2.py    # Phase 2 — baseline CNN: training, test evaluation & analysis outputs
  phase3.py    # Phase 3 — improved CNN, hyperparameter tuning grid, comparison with Phase 2
notebooks/
  project_colab.ipynb   # clones the repo and runs the phases on Colab
data/          # datasets (not in git - ~366 MB)
docs/          # assignment PDF and reports
outputs/       # each phase's output (not in git): outputs/phase1, outputs/phase2, outputs/phase3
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
python -m src.phase3          # runs the Phase 3 tuning grid and evaluates the best model
```

Phase 1 outputs (tables as `.csv`, figures as `.png`, split indices as `.csv`) are written to
`outputs/phase1/`.

Phase 2 outputs (training history & curves, best model checkpoint, test metrics, confusion
matrix, ROC curves, sample predictions) are written to `outputs/phase2/`. The default run is
15 epochs on Public Figures with Adam (`lr = 1e-3`, `batch_size = 32`); use a GPU runtime on
Colab (CPU training is much slower). Re-running `python -m src.phase2` resumes from
`outputs/phase2/last_checkpoint.pt` when the hyperparameters match; pass `--no-resume` to
train from scratch.

Phase 3 outputs are written to `outputs/phase3/`: per-experiment checkpoints/histories/curves
under `experiments/<name>/`, the tuning summary (`experiments_summary.csv` + `.png`), the best
model (`best_model.pt`, `best_experiment.json`, `architecture.txt`, `training_history.csv`,
`training_curves.png`), the full test evaluation set (metrics, per-class metrics, confusions,
confusion matrix, ROC, sample predictions, misclassified), and `comparison_with_phase2.csv`.
Each experiment is resumed from its own checkpoint when the configuration matches; pass
`--no-resume` to retrain all experiments from scratch.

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

## Phase 3 at a glance

* `ImprovedCNN`: same 7-convolution backbone + **BatchNorm2d** after every convolution +
  **Dropout** (Dropout2d after each block, Dropout before the classifier); **596,434 trainable
  parameters** (< 1,000,000).
* Training-only **data augmentation** (horizontal flip, ±8° rotation, colour jitter),
  **weight decay**, and a **hyperparameter-tuning grid** in `config.PHASE3_EXPERIMENTS`
  (6 experiments × 15 epochs): reference improved config plus one-factor variations of dropout,
  learning rate, optimizer (Adam / SGD), batch size, and augmentation. Best validation accuracy
  wins; its best checkpoint is evaluated on the test set and compared with Phase 2.
* Shared training/evaluation logic lives in `src/engine.py` (used by both Phase 2 and Phase 3).

## Phases

| Phase | Topic | Points |
|-------|-------|--------|
| 1 | Dataset exploration & preparation | 2 |
| 2 | CNN baseline — design & training | 25 |
| 3 | Model improvement & hyperparameter tuning | 20 |
| 4 | Model interpretation | 10 |
| 5 | Transfer Learning & face detection | 30 |
