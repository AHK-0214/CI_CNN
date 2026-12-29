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
  config.py    # seed, paths, split ratios, loader settings, Phases 2-4 settings + tuning grid
  data.py      # dataset exploration, train/val/test splitting, DataLoader + augmentation transforms
  model.py     # BaselineCNN (Phase 2) + ImprovedCNN (Phase 3) — from-scratch CNNs, < 1M params
  engine.py    # shared training loop, resume/checkpoint logic, metrics, test evaluation & artifacts
  artifacts.py # restore saved outputs snapshot + load saved results without retraining (Phases 1-4)
  viz.py       # plots: sample grids, count charts, training curves, tuning chart, CM, ROC, predictions,
               #        filters, feature maps, Grad-CAM and occlusion sensitivity
  phase1.py    # Phase 1 — dataset exploration & preparation
  phase2.py    # Phase 2 — baseline CNN: training, test evaluation & analysis outputs
  phase3.py    # Phase 3 — improved CNN, hyperparameter tuning grid, comparison with Phase 2
  phase4.py    # Phase 4 — model interpretation: filters, feature maps, Grad-CAM, occlusion sensitivity
notebooks/
  project_colab.ipynb        # clones the repo and runs Phases 1-4 on Colab (with a snapshot / retrain switch)
data/          # datasets (not in git - ~366 MB)
docs/          # assignment PDF and reports
outputs/       # each phase's output (not in git): outputs/phase1, phase2, phase3, phase4
               # (phase3_extended on Colab/Drive)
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
python -m src.phase3          # Phase 3: six tuning configurations with unified early stopping
python -m src.phase4          # Phase 4: interpret saved Phase 3 model (no retraining)
```

Phase 1 outputs (tables as `.csv`, figures as `.png`, split indices as `.csv`) are written to
`outputs/phase1/`.

Phase 2 outputs (training history & curves, best model checkpoint, test metrics, confusion
matrix, ROC curves, sample predictions) are written to `outputs/phase2/`. The default run is
15 epochs on Public Figures with Adam (`lr = 1e-3`, `batch_size = 32`); use a GPU runtime on
Colab (CPU training is much slower). Re-running `python -m src.phase2` resumes from
`outputs/phase2/last_checkpoint.pt` when the hyperparameters match; pass `--no-resume` to
train from scratch.

Phase 3 trains the six tuning configurations in `config.PHASE3_TUNING_EXPERIMENTS` with a
**unified early-stopping policy** applied to all six (E1–E6, including `E2_no_dropout`): every
experiment trains for at most `config.PHASE3_MAX_EPOCHS = 100` epochs and stops early when the
monitored validation accuracy does not improve by at least
`config.PHASE3_EARLY_STOPPING["min_delta"] = 0.003` for `patience = 8` consecutive epochs
(standard early stopping — Prechelt 1998; Keras `EarlyStopping`; PyTorch Lightning
`EarlyStopping`), restoring the best validation checkpoint.  The thresholds are calibrated to the
saved epoch-val accuracy curves so runs stop before the 100-epoch maximum and near the epoch
counts of the saved histories (replaying the curves with this rule stops at roughly E1 75 /
E2 21 / E3 87 / E4 86 / E5 65 / E6 58 vs saved 70/15/80/80/60/60).  A resumed run continues from
its saved checkpoint under this same policy (e.g. E2 continues from epoch 15 like the others).
Outputs are written to `outputs/phase3/` (or `outputs/phase3_extended/` with `--extended` / in
the notebook on Drive): per-experiment checkpoints/histories/curves under `experiments/<name>/`,
the tuning summary (`experiments_summary.csv` + `.png`), the best model (`best_model.pt`,
`best_experiment.json`, `architecture.txt`, `training_history.csv`, `training_curves.png`), the
full test evaluation set (metrics, per-class metrics, confusions, confusion matrix, ROC, sample
predictions, misclassified), and the two-row `comparison_with_phase2.csv` (Phase 2 baseline vs
the best Phase 3 model).  Each experiment is resumed from its own checkpoint when the
configuration matches and already-completed / early-stopped runs are not retrained; pass
`--no-resume` to retrain all experiments from scratch.  Results are written incrementally:
after every epoch the checkpoint is saved; after every finished experiment its best checkpoint
is evaluated on the test set (artifacts stored in `experiments/<name>/`) and the shared
`experiments_summary.csv`, `experiments_summary.png` and `progress.md` are updated, so an
interrupted run keeps all completed experiments.

Or on Colab: open `notebooks/project_colab.ipynb` for Phases 1–4; it clones the repo, installs
the requirements, prepares the data and runs the pipelines.

Phase 4 loads the saved best Phase 3 checkpoint (`outputs/phase3/best_model.pt`, i.e.
`E6_no_augmentation`) **without retraining** and writes interpretation artifacts to
`outputs/phase4/`: convolution filter grids and per-layer filter statistics/norms
(`filters_*.png`, `filter_norms.png`, `filter_stats.csv`), ReLU feature maps and activation
statistics (`feature_maps_*.png`, `feature_map_stats.csv`), Grad-CAM localisation for 6 correct +
6 misclassified test images (`gradcam_*.png`, `gradcam_metrics.csv`, `gradcam_summary.csv`), and
occlusion sensitivity on 6 of those images with Grad-CAM agreement metrics
(`occlusion_*.png`, `occlusion_*.csv`, `attribution_summary.csv`, `run_info.json`, `summary.txt`).
The interpreted test images are selected deterministically from the saved Phase 3
`test_predictions.csv` using the project seed. SHAP is not installed in the project environment,
so occlusion sensitivity is used as the second, model-agnostic attribution method. Run
`python -m src.phase4` after Phase 3 (options: `--phase3-dir`, `--output-dir`, `--device`,
`--correct`, `--wrong`, `--occlusion-samples`, `--no-save`).

### Saved snapshot switch (`RERUN_TRAINING`)

The main notebook has a single switch in section 3, `RERUN_TRAINING = False` by default.  With
`False` the notebook **does not train anything**: it restores the saved snapshot (extracting
`phase_outputs.zip` from `MyDrive/Colab Notebooks/CI_CNN/` when local `outputs/` folders are
missing) and loads the Phase 1–4 tables, metrics, histories and figures from disk via
`src/artifacts.py` — so re-running the notebook after the final network is trained just displays
the results.  Phase 4 reads the saved `outputs/phase4/` snapshot in this mode.  The final Phase 3
snapshot is read from `MyDrive/Colab Notebooks/CI_CNN/outputs/phase3_extended/` (with local
`outputs/phase3_extended/` / `outputs/phase3/` fallbacks).  The final snapshot contains all six
tuning experiments (E1–E6, including `E2_no_dropout`; older five-experiment snapshots are
accepted and the E2 row is merged from another snapshot when available).  Set
`RERUN_TRAINING = True` only to run the training pipeline again; checkpoints are then resumed
unless `RESUME_FROM_CHECKPOINTS = False` (retrain from scratch), so completed / early-stopped
runs and epochs do not consume runtime again — E2 continues from epoch 15 under the same
max-100 early-stopping policy as the other experiments.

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
  **weight decay**, and a single **hyperparameter-tuning comparison** of six configurations in
  `config.PHASE3_EXPERIMENTS` / `config.PHASE3_TUNING_EXPERIMENTS`: reference improved
  configuration `E1` plus one-factor variations of dropout (`E2`: no dropout), learning rate
  (`E3`), optimizer (`E4`: SGD + momentum), batch size (`E5`) and augmentation (`E6`).
  **Unified early stopping** replaces hand-picked per-experiment epoch counts and applies to all
  six experiments (including `E2_no_dropout`): max 100 epochs, monitor `val_acc`,
  `min_delta = 0.003`, `patience = 8`, restore the best validation checkpoint (ties broken by
  lower validation loss).  Best validation accuracy wins; its best checkpoint is evaluated on
  the test set and compared with Phase 2.
* Shared training/evaluation logic lives in `src/engine.py` (used by both Phase 2 and Phase 3).

The saved final snapshot (6/6 experiments; the saved histories ended at 70/15/80/80/60/60 epochs
under earlier fixed budgets; `RERUN_TRAINING = False` loads these results without training,
while `True` continues from the checkpoints under the unified max-100 early-stopping policy):

| Experiment | Epochs done | Best epoch | Best val acc | Best val loss | Test acc | Test loss |
|---|---|---|---|---|---|---|
| `E1_bn_drop0.3_aug_adam_1e-3` | 70 | 70 | 96.49% | 0.1472 | **93.48%** | 0.2603 |
| `E2_no_dropout` | 15 | 13 | 96.11% | 0.1536 | 90.33% | 0.3483 |
| `E3_adam_lr3e-4` | 80 | 79 | 94.97% | 0.1992 | 91.68% | 0.3144 |
| `E4_sgd_lr1e-2` | 80 | 78 | 94.80% | 0.2064 | 92.03% | 0.3024 |
| `E5_batch64` | 60 | 58 | 95.77% | 0.1483 | 92.18% | 0.2823 |
| `E6_no_augmentation` | 60 | 60 | **98.66%** | **0.0672** | 93.20% | 0.2726 |

`E6_no_augmentation` wins by validation accuracy (98.66%, val loss 0.0672; test acc 93.20%,
test loss 0.2726, macro F1 93.21%, macro AUC 0.9987, top-5 97.85%), improving test accuracy by
+8.50 pp over the Phase 2 baseline (84.70%).  `E1` has the highest test accuracy (93.48%) but a
lower validation accuracy (96.49%), and model selection uses validation only.  The saved
`E2_no_dropout` history (15 epochs) peaks at epoch 13 (val 96.11%, test 90.33%) and then
degrades by epoch 15 (val 92.60%, val loss 0.2483, train acc 97.96%), illustrating why early
stopping / best-checkpoint restoration matters; resuming E2 under the unified policy continues
from that saved epoch-15 checkpoint and keeps the best validation checkpoint.  Replaying the
saved curves with the current `min_delta = 0.003`, `patience = 8` rule stops at about epochs
E1 75 / E2 21 / E3 87 / E4 86 / E5 65 / E6 58 — before the 100-epoch maximum and close to the
saved history lengths (E6 already stops at epoch 58 inside its saved 60-epoch history).  The
notebook writes Phase 3 outputs to Google Drive
(`PERSIST_TO_DRIVE = True`), so every completed experiment / epoch survives Colab timeouts and
the next session resumes from there.  Results are written incrementally: after every epoch the
checkpoint is saved; after every finished experiment its best checkpoint is evaluated on the
test set (metrics, confusion matrix, ROC, predictions stored in `experiments/<name>/`) and the
shared `experiments_summary.csv`, `experiments_summary.png` and `progress.md` are updated.  The
final comparison table has two rows (Phase 2 baseline and the final Phase 3 model).

## Phase 4 at a glance

* Interprets the saved Phase 3 winner (`E6_no_augmentation`, 93.20 % test accuracy) **without
  retraining or changing weights**.
* **Filters:** five convolution layers across early/middle/late depth; first-layer RGB kernels and
  channel-averaged deeper kernels, per-layer weight statistics and per-filter L2 norms.
* **Feature maps:** ReLU activations from block 1 to block 4, with statistics showing the expected
  hierarchy (high-resolution dense edge maps early → sparse, wide, coarse face-layout maps late).
* **Grad-CAM:** predicted-class maps for 6 correct + 6 misclassified test images (mean central-face
  mass 0.518 vs 0.36 chance; 0.491 correct, 0.545 misclassified), showing that errors are
  face-driven lookalike confusions rather than background shortcuts.
* **Occlusion sensitivity:** 32×32 grey patch, stride 32 (7×7 grid), on 3 correct + 3
  misclassified images; mean central positive-drop share 0.453 (chance 0.36) and moderate agreement
  with Grad-CAM (Pearson r = 0.541, top-25 % mask IoU = 0.491).

## Phases

| Phase | Topic | Points |
|-------|-------|--------|
| 1 | Dataset exploration & preparation | 2 |
| 2 | CNN baseline — design & training | 25 |
| 3 | Model improvement & hyperparameter tuning | 20 |
| 4 | Model interpretation | 10 |
| 5 | Transfer Learning & face detection | 30 |
