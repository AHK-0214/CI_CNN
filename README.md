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
  config.py    # seed, paths, split ratios, loader settings, Phases 2-5 settings + tuning grid
  data.py      # dataset exploration, train/val/test splitting, DataLoader + augmentation transforms
  model.py     # BaselineCNN (Phase 2) + ImprovedCNN (Phase 3) — from-scratch CNNs, < 1M params
  engine.py    # shared training loop, resume/checkpoint logic, metrics, test evaluation & artifacts
  artifacts.py # restore saved outputs snapshot + load saved results without retraining (Phases 1-5)
  viz.py       # plots: sample grids, count charts, training curves, tuning chart, CM, ROC, predictions,
               #        filters, feature maps, Grad-CAM, occlusion sensitivity, detection & transfer comparison
  phase1.py    # Phase 1 — dataset exploration & preparation
  phase2.py    # Phase 2 — baseline CNN: training, test evaluation & analysis outputs
  phase3.py    # Phase 3 — improved CNN, hyperparameter tuning grid, comparison with Phase 2
  phase4.py    # Phase 4 — model interpretation: filters, feature maps, Grad-CAM, occlusion sensitivity
  phase5.py    # Phase 5 — transfer learning (frozen backbone + new head) & MTCNN face detection
  finetune.py  # Bonus — partial fine-tuning: unfreeze the last conv block(s) + head (sweep)
  celebrity_twin.py  # Bonus — "Celebrity Twin": rank any photo against the 11 celebrities
                     #         (MTCNN + Phase 5 model, Gradio app, Twin Certificate)
notebooks/
  project_colab.ipynb        # clones the repo and runs Phases 1-5 on Colab (with a snapshot / retrain switch)
data/          # datasets (not in git - ~366 MB)
docs/          # assignment PDF and reports
outputs/       # each phase's output (not in git): outputs/phase1, phase2, phase3, phase4, phase5
               # (phase3_extended on Colab/Drive)
```

## Datasets

Two independent datasets are used:

* `data/Public Figures` - **50** identities, layout `<person>/{train,test}/`
  (350 train + 80 test images per person → 21,500 images).
* `data/Celebrity Faces` - **11** celebrities (different people from the 50 above),
  layout `<celebrity>/` with **no predefined split**
  (10 classes × 100 + 1 class × 200 → 1,200 images). Phase 5 writes an MTCNN-processed copy to
  `data/Celebrity Faces MTCNN/` with the same class/folder structure.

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
python -m src.phase5          # Phase 5: transfer learning + MTCNN face detection (needs facenet-pytorch)
python -m src.finetune        # Bonus: partial fine-tuning of the Phase 5 transfer model
python -m src.celebrity_twin  # Bonus: "Celebrity Twin" demo artifacts (needs the Phase 5 model)
python -m src.celebrity_twin --app   # Bonus: interactive Gradio app (pip install gradio)
```

Phase 1 outputs (tables as `.csv`, figures as `.png`, split indices as `.csv`) are written to
`outputs/phase1/`.

Phase 2 outputs (training history & curves, best model checkpoint, test metrics, confusion
matrix, ROC curves, sample predictions, `misclassified.png` and `misclassified_reference.png` —
each misclassified test image next to an example of the predicted person) are written to
`outputs/phase2/`. The default run is on Public Figures with Adam (`lr = 1e-3`,
`batch_size = 32`) and uses the **same training policy as Phase 3**: at most
`config.PHASE2_MAX_EPOCHS = 100` epochs with early stopping on `val_acc`
(`min_delta = 0.003`, `patience = 8`, restore the best validation checkpoint), so the baseline
vs improved comparison is fair. Use a GPU runtime on Colab (CPU training is much slower).
Re-running `python -m src.phase2` resumes from `outputs/phase2/last_checkpoint.pt` when the
hyperparameters match (an older 15-epoch checkpoint continues from epoch 15 under the same
max-100 early-stopping policy); pass `--no-resume` to train from scratch and
`--no-early-stopping` to train all epochs without early stopping.

Phase 3 trains the six tuning configurations in `config.PHASE3_TUNING_EXPERIMENTS` with a
**unified early-stopping policy** applied to all six (E1–E6, including `E2_no_dropout`): every
experiment trains for at most `config.PHASE3_MAX_EPOCHS = 100` epochs and stops early when the
monitored validation accuracy does not improve by at least
`config.PHASE3_EARLY_STOPPING["min_delta"] = 0.003` for `patience = 8` consecutive epochs
(standard early stopping — Prechelt 1998; Keras `EarlyStopping`; PyTorch Lightning
`EarlyStopping`), restoring the best validation checkpoint.  A resumed run continues from
its saved checkpoint under this same policy; the saved final snapshot has all six
experiments stopped early at 87 / 31 / 93 / 93 / 58 / 51 epochs (best epochs 86 / 23 /
92 / 90 / 56 / 43).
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

Or on Colab: open `notebooks/project_colab.ipynb` for Phases 1–5; it clones the repo, installs
the requirements, prepares the data and runs the pipelines. Phase 5 needs `facenet-pytorch`
(MTCNN), which is **not** in `requirements.txt` because its source distribution pulls in a
Pillow rebuild that can fail on Colab; the notebook installs it with
`pip install --no-deps facenet-pytorch` (Colab already ships Pillow/torch/numpy/requests).
For a local install use the same command after `pip install -r requirements.txt`.

Phase 4 loads the saved best Phase 3 checkpoint (`outputs/phase3/best_model.pt`, i.e.
`E2_no_dropout`) **without retraining** and writes interpretation artifacts to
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

Phase 5 loads the saved best Phase 3 checkpoint as the **source model**, **replaces the 50-class
classifier with a new 11-class head**, **freezes all earlier layers**, and trains only the head on
the Celebrity Faces train split (using frozen-backbone features). It evaluates the transfer model on
the **original** Celebrity Faces test set, then runs **MTCNN face detection**
(`facenet-pytorch`, `MTCNN(keep_all=True, thresholds=[0.6, 0.7, 0.7])`), crops the main face
(largest box, 25 % margin) into `data/Celebrity Faces MTCNN/` keeping the same class folders and
file names, and **re-evaluates on the identical split**.  Results (detection tables + grid, head
training artifacts, `original/` and `processed/` test evaluations, comparison table/figure,
`run_info.json`, `summary.txt`) are written to `outputs/phase5/`. Run `python -m src.phase5` after
Phase 3 (options: `--phase3-dir`, `--output-dir`, `--processed-dir`, `--device`, `--epochs`,
`--skip-detection`, `--force-detection`, `--no-resume`, `--no-save`).

### Saved snapshot switch (`RERUN_TRAINING`)

The main notebook has a single switch in section 3, `RERUN_TRAINING = False` by default.  With
`False` the notebook **does not train anything**: it restores the saved snapshot (extracting
`phase_outputs.zip` from `MyDrive/Colab Notebooks/CI_CNN/` when local `outputs/` folders are
missing) and loads the Phase 1–5 tables, metrics, histories and figures from disk via
`src/artifacts.py` — so re-running the notebook after the final network is trained just displays
the results.  Phase 4 reads the saved `outputs/phase4/` snapshot and Phase 5 reads the saved
`outputs/phase5/` snapshot in this mode.  If a phase's saved outputs are missing from the
snapshot, that phase's cell runs it automatically instead of failing (Phase 2/3 train, Phase 4
interprets the restored Phase 3 model, Phase 5 trains the new head and runs MTCNN).  A saved
Phase 2 snapshot trained under the older fixed-budget / no-early-stopping policy is detected as
stale (`run_info.json`) and retrained automatically under the same max-100 epoch +
early-stopping policy as Phase 3; the current Phase 2 snapshot already follows that policy
(best checkpoint epoch 12, early-stopped at epoch 17).  The final Phase 3
snapshot is read from `MyDrive/Colab Notebooks/CI_CNN/outputs/phase3_extended/` (with local
`outputs/phase3_extended/` / `outputs/phase3/` fallbacks).  The final snapshot contains all six
tuning experiments (E1–E6, including `E2_no_dropout`; older five-experiment snapshots are
accepted and the E2 row is merged from another snapshot when available).  Set
`RERUN_TRAINING = True` only to run the training pipeline again; checkpoints are then resumed
unless `RESUME_FROM_CHECKPOINTS = False` (retrain from scratch), so completed / early-stopped
runs and epochs do not consume runtime again.

## Phase 2 baseline at a glance

* `BaselineCNN`: 7 convolution layers (3×3, ReLU) in 4 blocks with 2×2 max-pooling, global
  average pooling and a linear classifier (50 classes) — **595,026 trainable parameters**
  (< 1,000,000 limit), trained from scratch (no pretrained weights):
  7 conv layers = **582,176** (581,472 weights + 704 biases) + Linear 256→50 = **12,850**
  (12,800 weights + 50 biases). Per-layer table is saved to `outputs/phase2/architecture.txt`.
* Deliberately **no** data augmentation, dropout, weight decay or BatchNorm, so later phases
  have a clean baseline to improve against.
* Trained under the **same max-100-epoch + early-stopping policy as Phase 3** (monitor
  `val_acc`, `min_delta = 0.003`, `patience = 8`, restore best checkpoint) for a fair comparison;
  the saved run resumed from the earlier 15-epoch checkpoint, early-stopped at epoch 17, and keeps
  the best checkpoint from epoch 12 (97.66 % validation accuracy, 84.70 % test accuracy).
* Best checkpoint = highest validation accuracy (ties broken by lower validation loss).
* For every misclassified sample, `misclassified_reference.png` (loaded or regenerated from
  `test_predictions.csv` even in snapshot mode) shows the true test image beside an example of
  the predicted person.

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

The saved final snapshot (6/6 experiments; all six were trained under the unified early-stopping
policy and stopped at 87 / 31 / 93 / 93 / 58 / 51 epochs; `RERUN_TRAINING = False` loads these
results without training, while `True` continues from the checkpoints under the same policy):

| Experiment | Epochs done | Best epoch | Best val acc | Best val loss | Test acc | Test loss |
|---|---|---|---|---|---|---|
| `E1_bn_drop0.3_aug_adam_1e-3` | 87 | 86 | 97.20% | 0.1213 | **94.62%** | **0.2254** |
| `E2_no_dropout` | 31 | 23 | **99.23%** | **0.0430** | 94.17% | 0.2296 |
| `E3_adam_lr3e-4` | 93 | 92 | 96.34% | 0.1555 | 92.85% | 0.2697 |
| `E4_sgd_lr1e-2` | 93 | 90 | 96.14% | 0.1525 | 93.10% | 0.2651 |
| `E5_batch64` | 58 | 56 | 95.20% | 0.1945 | 92.25% | 0.2974 |
| `E6_no_augmentation` | 51 | 43 | 97.43% | 0.1414 | 91.22% | 0.3577 |

`E2_no_dropout` wins by validation accuracy (99.23%, val loss 0.0430; test acc 94.17%,
test loss 0.2296, macro F1 94.24%, macro AUC 0.9989, top-5 98.42%), improving test accuracy by
+9.47 pp over the Phase 2 baseline (84.70%).  `E1` has the highest test accuracy (94.62%) and
lowest test loss (0.2254) but a lower validation accuracy (97.20%), and model selection uses
validation only; the 0.45 pp E1–E2 test gap is within single-seed noise.  Under the unified
policy `E2_no_dropout` is fast (31 epochs, ≈ 0.83 h) and peaks at epoch 23, then drifts slightly
down to 98.03% validation accuracy by epoch 31; best-checkpoint restoration preserves the 99.23%
peak.  `E6_no_augmentation` is the reanalysis cautionary case: 97.43% validation accuracy but the
lowest test accuracy (91.22%) and highest test loss (0.3577), a 6.21 pp validation–test gap.
The notebook writes Phase 3 outputs to Google Drive
(`PERSIST_TO_DRIVE = True`), so every completed experiment / epoch survives Colab timeouts and
the next session resumes from there.  Results are written incrementally: after every epoch the
checkpoint is saved; after every finished experiment its best checkpoint is evaluated on the
test set (metrics, confusion matrix, ROC, predictions stored in `experiments/<name>/`) and the
shared `experiments_summary.csv`, `experiments_summary.png` and `progress.md` are updated.  The
final comparison table has two rows (Phase 2 baseline and the final Phase 3 model).

## Phase 4 at a glance

* Interprets the saved Phase 3 winner (`E2_no_dropout`, 94.17 % test accuracy) **without
  retraining or changing weights**.
* **Filters:** five convolution layers across early/middle/late depth (`features.0, 3, 7, 17, 21`);
  first-layer RGB kernels and channel-averaged deeper kernels, per-layer weight statistics and
  per-filter L2 norms.
* **Feature maps:** ReLU activations from block 1 to block 4 (`features.2, 5, 12, 16, 19, 23`),
  with statistics showing the expected hierarchy (high-resolution dense edge maps early → sparse,
  wide, coarse face-layout maps late; no dead ReLU stage).
* **Grad-CAM:** predicted-class maps for 6 correct + 6 misclassified test images (mean central-face
  mass 0.514 vs 0.36 chance; 0.512 correct, 0.516 misclassified), showing that errors are
  face-driven lookalike confusions rather than background shortcuts.
* **Occlusion sensitivity:** 32×32 grey patch, stride 32 (7×7 grid), on 3 correct + 3
  misclassified images; mean central positive-drop share 0.588 (chance 0.36) and moderate agreement
  with Grad-CAM (Pearson r = 0.531, top-25 % mask IoU = 0.345).

## Phase 5 at a glance

* Source model = the saved Phase 3 winner `E2_no_dropout` (50 Public Figures classes,
  596,434 params, 94.17 % test). The 50-class classifier is **replaced** by a new 11-class head
  (`Dropout(0.3) → Linear(256 → 11)`, 2,827 params) and the backbone (583,584 params) is **frozen**;
  only the head is trained on Celebrity Faces (840 / 180 / 180 split, seed 429).
* Transfer model on the **original** Celebrity Faces test set: **33.33 %** accuracy, macro-F1 0.300,
  macro-AUC 0.802, top-5 83.89 % — well above the 9.1 % chance level but a **weak** linear probe,
  because the backbone was trained from scratch on the 50 Public Figures identities rather than on
  generic faces.
* **MTCNN** (`thresholds=[0.6, 0.7, 0.7]`, `keep_all=True`) detects a face in **1,199 / 1,200
  (99.92 %)** images; the largest of multiple faces is kept (113 multi-face images). On the
  MTCNN-cropped test set (identical split) the same model scores **42.22 %** accuracy
  (macro-F1 0.364, macro-AUC 0.861, top-5 86.11 %) — i.e. face cropping **helps clearly here**
  (**+8.89 pp**, +16 test images) by centring and scale-normalising the face and trimming excess
  border clutter.
* **Follow-up margin sweep** (`outputs/phase5/margin_experiment/`): Public Figures images are
  already much tighter than MTCNN's face box (mean box width ×1.32, height ×1.77, area ×2.40 of
  the frame; 90.8 % of boxes cover the whole frame), while original Celebrity Faces faces occupy
  only ~17 % of the frame area. Forcing Celebrity Faces to that tightness (margin −0.20…0.00)
  **hurts** (test accuracy 42.22 % → 23.89–25.56 %), because cropping inside the MTCNN box cuts
  off facial features; moderate context (+0.25–+0.40) is best (39–42 % test, 43.89 % validation
  peak). So the source was **not** trained on full scenes with background/hair, and applying MTCNN
  before Phase 1/2 would have been nearly a no-op on Public Figures.
* Discussion: fine-tuning the last convolutional block on Celebrity Faces (and/or standardising
  framing across both domains) is the natural next step rather than earlier MTCNN alone.

## Bonus — partial fine-tuning of the transfer model

`src/finetune.py` (run after Phase 5) takes the Phase 5 idea one step further: instead of keeping
the whole backbone frozen (linear probing), the **last conv block(s) are unfrozen** and fine-tuned
together with the new 11-class head on the Celebrity Faces train split. Nothing else changes, so the
comparison with the frozen-backbone result is fair (same source checkpoint, same split seeds, same
metrics).

* **Sweep over how much to unfreeze** (`config.PHASE5_FT_VARIANTS`):
  `ft_last1` = last conv block + head (≈ 298 k trainable params) and
  `ft_last2` = last two conv blocks + head (≈ 520 k trainable params); everything earlier stays
  frozen so the generic edge/texture layers are preserved and only the highest-level identity
  features adapt.
* **Discriminative learning rates**: `1e-4` for the unfrozen conv layers, `1e-3` for the new head
  (a single LR either destroys the pretrained filters or under-trains the new head), Adam,
  weight decay `1e-4`, head dropout `0.3`, light augmentation (the same Phase 3 transform) against
  overfitting on the 840 training images, early stopping on `val_acc`
  (`min_delta = 0.003`, `patience = 10`), best checkpoint restored.
* **Evaluation**: every variant is evaluated on the **original** and the **MTCNN-processed** test
  sets with the identical split, and compared row-by-row with the saved frozen-backbone Phase 5
  result (`outputs/phase5/finetune/comparison.csv` + `comparison.png`).
* Outputs live in `outputs/phase5/finetune/` (`<variant>/` per run with its own history, curves,
  `finetuned_model.pt`, `original/` + `processed/` test artifacts, plus the sweep-level
  `comparison.*` — `comparison.csv`, `comparison.png` and a ready-to-paste
  `comparison.md` Markdown table for the report — `run_info.json` and `summary.txt`). The notebook loads them through
  `src.artifacts.load_finetune_outputs()` when `RERUN_TRAINING = False`, so the bonus section
  displays without retraining (if `outputs/phase5/finetune/` is not in the restored snapshot, that
  notebook cell runs the sweep instead — about 20–30 min on a Colab GPU, i.e. 2 variants × ≤ 60
  epochs on 840 images); `python -m src.finetune` resumes finished variants from their own
  checkpoints (`--no-resume` retrains, `--variants ft_last2` runs a subset).

## Bonus — "Celebrity Twin" (playful demo on top of Phase 5)

`src/celebrity_twin.py` turns the Phase 5 model into a small feature: upload **any** photo and it
answers *"which of the 11 celebrities do I look like?"* — with the whole softmax breakdown instead
of a single label. It trains nothing: it reuses the saved `outputs/phase5/transfer_model.pt` and the
same MTCNN preprocessing as Phase 5 (main face → 25 % margin crop → 224 × 224).

* **Pipeline** (`analyze_face`): MTCNN detects the largest face, the crop goes through the frozen
  backbone + 11-class head, and `torch.softmax` gives a probability per celebrity. The ranked
  top-3 is displayed as bars/percentages (never just `argmax`).
* **Verdict text** (`twin_caption`): > 70 % top-1 → *"Uncanny resemblance to X!"*; 40–70 % →
  *"Strong X vibes, with a hint of Y."*; < 40 % → *"You're a unique blend — no strong match, but
  closest to X."*
* **Twin Certificate** (`render_certificate`, pure Pillow): a shareable 1200 × 760 card with the
  user's cropped face, the celebrity reference photo, the match percentage, the caption and a
  runner-up line — so the demo has a visual deliverable.
* **Gradio app** (`build_demo`, `python -m src.celebrity_twin --app [--share]`): upload / webcam
  photo → verdict, `gr.Label` top-3 breakdown, detected-face-vs-top-match card and the certificate.
  `gradio` is optional and imported lazily (`pip install gradio`), like `facenet-pytorch`.
* **Report artifacts** (`python -m src.celebrity_twin`, written to
  `outputs/phase5/celebrity_twin/`): `twins_pipeline.png` (input → detected/cropped face),
  `twins_rankings.png` (top-3 bar chart per demo photo), `certificates.png` + individual
  `certificates/*.png`, `references/*.png`, `twins_predictions.csv`, and the honest
  `twins_consistency.csv` / `twins_test_predictions.csv` from re-running the exact upload pipeline
  on the whole Celebrity Faces test split (how often the top-1 twin is the true identity, mean
  top-1 confidence, mean top1–top2 margin). Demo "user photos" are Public Figures test identities
  (people outside the 11 classes) plus two held-out celebrity test images as a sanity check.
* The notebook loads the saved artifacts through `src.artifacts.load_celebrity_twin_outputs()` when
  `RERUN_TRAINING = False` (no model, no MTCNN needed) and runs the demo otherwise; `--image me.jpg`
  scores a single photo from the CLI.
* Honest limitation (documented in the report): the output is always relative to the same 11
  identities the head was trained on, so it is a ranking within a tiny closed set, not a general
  face-similarity measure. Lighting, pose and image quality change MTCNN's crop and therefore the
  prediction, and the transfer model itself is only ~42 % accurate on those 11 people.

## Phases

| Phase | Topic | Points |
|-------|-------|--------|
| 1 | Dataset exploration & preparation | 2 |
| 2 | CNN baseline — design & training | 25 |
| 3 | Model improvement & hyperparameter tuning | 20 |
| 4 | Model interpretation | 10 |
| 5 | Transfer Learning & face detection | 30 |
