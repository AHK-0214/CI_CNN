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
  artifacts.py # restore saved outputs snapshot + load saved results without retraining
  viz.py       # plots: sample grids, count charts, training curves, tuning chart, CM, ROC, predictions
  phase1.py    # Phase 1 — dataset exploration & preparation
  phase2.py    # Phase 2 — baseline CNN: training, test evaluation & analysis outputs
  phase3.py    # Phase 3 — improved CNN, hyperparameter tuning grid, comparison with Phase 2
notebooks/
  project_colab.ipynb        # clones the repo and runs Phases 1-3 on Colab (screening grid + extended Phase 3 stage)
data/          # datasets (not in git - ~366 MB)
docs/          # assignment PDF and reports
outputs/       # each phase's output (not in git): outputs/phase1, phase2, phase3 (+ phase3_extended for the extended stage)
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
python -m src.phase3 --extended   # Phase 3 extended: still-improving experiments, per-experiment epochs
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

Phase 3 extended outputs go to `outputs/phase3_extended/` (same artifact layout as Phase 3,
plus a 3-row comparison table: Phase 2 baseline, original 15-epoch Phase 3 run, extended run).
When the previous `outputs/phase3/experiments/<name>/` checkpoints are present (locally, or on
Colab after extracting the `phase_outputs.zip` from the main notebook), each experiment resumes
from its last saved epoch instead of restarting.  Results are written incrementally: after
every epoch the checkpoint is saved; after every finished experiment its best checkpoint is
evaluated on the test set (metrics, confusion matrix, ROC, predictions stored in
`experiments/<name>/`) and the shared `experiments_summary.csv`, `experiments_summary.png` and
`progress.md` are updated, so an interrupted run keeps all completed experiments.

Or on Colab: open `notebooks/project_colab.ipynb` for Phases 1–3 (including the extended
Phase 3 stage); it clones the repo, installs the requirements, prepares the data and runs the
pipelines.

### Saved snapshot switch (`RERUN_TRAINING`)

The main notebook has a single switch in section 3, `RERUN_TRAINING = False` by default.  With
`False` the notebook **does not train anything**: it restores the saved snapshot (extracting
`phase_outputs.zip` from `MyDrive/Colab Notebooks/CI_CNN/` when local `outputs/` folders are
missing) and loads the Phase 1–3 / extended tables, metrics, histories and figures from disk via
`src/artifacts.py` — so re-running the notebook after the final network is trained just displays
the results.  The final extended snapshot is read from
`MyDrive/Colab Notebooks/CI_CNN/outputs/phase3_extended/` (with local
`outputs/phase3_extended/` / `outputs/phase3/` fallbacks).  Set `RERUN_TRAINING = True` only to
run the training pipeline again; checkpoints are then resumed unless
`RESUME_FROM_CHECKPOINTS = False` (retrain from scratch).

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

### Phase 3 extended run (longer training for the still-improving experiments)

The 15-epoch screening grid showed that `E2_no_dropout` converged at epoch 13 (best val acc
96.11%, then declined to 92.60% at epoch 15), while the other five experiments were still
improving at epoch 15.  The extended stage therefore trains only those five from their
screening checkpoints with a per-experiment epoch budget (`config.PHASE3_EXTENDED_EPOCHS`:
E1 70, E3 80, E4 80, E5 60, E6 60 — 350 epochs in total, 275 after the 15-epoch checkpoints);
`E2_no_dropout` is not retrained.  The run is complete (5/5 experiments):

| Experiment | Budget | Best epoch | Best val acc | Best val loss | Test acc | Test loss |
|---|---|---|---|---|---|---|
| `E1_bn_drop0.3_aug_adam_1e-3` | 70 | 70 | 96.49% | 0.1472 | **93.48%** | 0.2603 |
| `E3_adam_lr3e-4` | 80 | 79 | 94.97% | 0.1992 | 91.68% | 0.3144 |
| `E4_sgd_lr1e-2` | 80 | 78 | 94.80% | 0.2064 | 92.03% | 0.3024 |
| `E5_batch64` | 60 | 58 | 95.77% | 0.1483 | 92.18% | 0.2823 |
| `E6_no_augmentation` | 60 | 60 | **98.66%** | **0.0672** | 93.20% | 0.2726 |

`E6_no_augmentation` wins by validation accuracy (98.66%, val loss 0.0672; test acc 93.20%,
test loss 0.2726, macro F1 93.21%, macro AUC 0.9987, top-5 97.85%), improving test accuracy by
+8.50 pp over the Phase 2 baseline (84.70%) and +2.88 pp over the 15-epoch screening winner
`E2_no_dropout` (90.33%).  `E1` has the highest test accuracy (93.48%) but a lower validation
accuracy (96.49%), and model selection uses validation only.

`PHASE3_EXTENDED_EXPERIMENTS` contains exactly these five (same configurations as Phase 3,
plus an `"epochs"` key each); pass `epochs=...` to `run_phase3` / `--epochs` on the CLI to
override all budgets.  The extended stage is part of `notebooks/project_colab.ipynb` (Phase 3B,
after the Phase 3A screening grid) and can also be run from the CLI with
`python -m src.phase3 --extended`; it reuses `run_phase3` with
`output_dir="outputs/phase3_extended"` and `resume_from="outputs/phase3"`.  In the notebook the
output directory is on Google Drive by default (`PERSIST_TO_DRIVE = True`), so every completed
experiment / epoch survives Colab timeouts and the next session resumes from there.  Results
are written incrementally: after every epoch the checkpoint is saved; after every finished
experiment its best checkpoint is evaluated on the test set (metrics, confusion matrix, ROC,
predictions stored in `experiments/<name>/`) and the shared `experiments_summary.csv`,
`experiments_summary.png` and `progress.md` are updated.  The final comparison table has three
rows (Phase 2 baseline, 15-epoch Phase 3 screening run, extended run).

## Phases

| Phase | Topic | Points |
|-------|-------|--------|
| 1 | Dataset exploration & preparation | 2 |
| 2 | CNN baseline — design & training | 25 |
| 3 | Model improvement & hyperparameter tuning | 20 |
| 4 | Model interpretation | 10 |
| 5 | Transfer Learning & face detection | 30 |
