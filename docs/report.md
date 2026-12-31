# Phase 1–5 Report — Face Recognition with Convolutional Neural Networks

**Computational Intelligence Course Project — Ferdowsi University of Mashhad, Department of Computer Engineering**

**Team members' names and student IDs:** Amirhossein Kooshesh 4011262429

All numbers, tables and figures in this report are produced by `notebooks/project_colab.ipynb`, which
clones the project repository and runs the modules in `src/` from the two datasets and the fixed seed
recorded in `src/config.py` (`SEED = 429`). With `RERUN_TRAINING = False` (the default) the notebook
loads the saved snapshot (`outputs/phase1`, `outputs/phase2`, `outputs/phase3`, `outputs/phase4`,
`outputs/phase5`, or the Google Drive snapshot) and displays the same results without retraining;
Phase 4 model interpretation always reuses the saved Phase 3 checkpoint and never retrains, and Phase 5
reuses the saved Phase 3 checkpoint to train only a new classifier head. With
`RERUN_TRAINING = True` the notebook resumes or re-runs the training modules. Re-running the
notebook regenerates every number and figure used here. The project repository is <https://github.com/AHK-0214/CI_CNN>.

---

# Phase 1 — Dataset exploration & preparation (2 points)

Two independent datasets are used in this project:

* **Public Figures** — 50 identities in `<person>/{train, test}/` folders; used for Phases 2–4.
* **Celebrity Faces** — 11 different celebrities in `<celebrity>/` folders with no predefined split;
  used later for Phase 5 (transfer learning / face detection).

## Question A — Public Figures dataset

### Structure (verified)

The folder layout is `data/Public Figures/<person>/{train, test}/*.jpg`. There are **50 identities**,
one independent class per person, and every class follows the same `train` / `test` convention — no
class is missing either folder and no class folder is empty. All 21,500 images are RGB JPEG files of
size **256 × 256** pixels; they are tightly cropped face photographs.

### Number of images per class (train / test)

Every class has exactly **350 train** and **80 test** images (430 total). The classes are perfectly
balanced, so no class weighting is needed.

| # | Class (person) | Train | Test | Total |
|---:|---|---:|---:|---:|
| 1 | Barack Obama | 350 | 80 | 430 |
| 2 | Clive Owen | 350 | 80 | 430 |
| 3 | Colin Farrell | 350 | 80 | 430 |
| 4 | Colin Powell | 350 | 80 | 430 |
| 5 | Cristiano Ronaldo | 350 | 80 | 430 |
| 6 | Daniel Craig | 350 | 80 | 430 |
| 7 | Daniel Radcliffe | 350 | 80 | 430 |
| 8 | David Beckham | 350 | 80 | 430 |
| 9 | David Duchovny | 350 | 80 | 430 |
| 10 | Drew Barrymore | 350 | 80 | 430 |
| 11 | Eva Mendes | 350 | 80 | 430 |
| 12 | George Clooney | 350 | 80 | 430 |
| 13 | Gwyneth Paltrow | 350 | 80 | 430 |
| 14 | Halle Berry | 350 | 80 | 430 |
| 15 | Hugh Grant | 350 | 80 | 430 |
| 16 | Hugh Jackman | 350 | 80 | 430 |
| 17 | Hugh Laurie | 350 | 80 | 430 |
| 18 | Jennifer Aniston | 350 | 80 | 430 |
| 19 | Jennifer Lopez | 350 | 80 | 430 |
| 20 | Jennifer Love Hewitt | 350 | 80 | 430 |
| 21 | Jessica Alba | 350 | 80 | 430 |
| 22 | Jessica Simpson | 350 | 80 | 430 |
| 23 | Jodie Foster | 350 | 80 | 430 |
| 24 | John Travolta | 350 | 80 | 430 |
| 25 | Julia Roberts | 350 | 80 | 430 |
| 26 | Kate Winslet | 350 | 80 | 430 |
| 27 | Katherine Heigl | 350 | 80 | 430 |
| 28 | Keira Knightley | 350 | 80 | 430 |
| 29 | Leonardo DiCaprio | 350 | 80 | 430 |
| 30 | Lindsay Lohan | 350 | 80 | 430 |
| 31 | Lucy Liu | 350 | 80 | 430 |
| 32 | Matt Damon | 350 | 80 | 430 |
| 33 | Mel Gibson | 350 | 80 | 430 |
| 34 | Meryl Streep | 350 | 80 | 430 |
| 35 | Miley Cyrus | 350 | 80 | 430 |
| 36 | Morgan Freeman | 350 | 80 | 430 |
| 37 | Nicole Kidman | 350 | 80 | 430 |
| 38 | Oprah Winfrey | 350 | 80 | 430 |
| 39 | Orlando Bloom | 350 | 80 | 430 |
| 40 | Reese Witherspoon | 350 | 80 | 430 |
| 41 | Renee Zellweger | 350 | 80 | 430 |
| 42 | Ricky Martin | 350 | 80 | 430 |
| 43 | Salma Hayek | 350 | 80 | 430 |
| 44 | Sharon Stone | 350 | 80 | 430 |
| 45 | Simon Cowell | 350 | 80 | 430 |
| 46 | Tom Cruise | 350 | 80 | 430 |
| 47 | Tony Blair | 350 | 80 | 430 |
| 48 | Uma Thurman | 350 | 80 | 430 |
| 49 | Victoria Beckham | 350 | 80 | 430 |
| 50 | Will Smith | 350 | 80 | 430 |
| | **Total** | **17,500** | **4,000** | **21,500** |

The full table is also saved as `outputs/phase1/01_public_figures_counts.csv`, and the bar chart of
counts per class is `outputs/phase1/pf_counts.png`:

![Public Figures — images per class (train vs test)](../outputs/phase1/pf_counts.png)

### Sample images and visual comparison

Four random images per identity are shown below (one identity per row; split into five blocks of ten
classes so the figure stays readable). The figures are
`outputs/phase1/pf_samples_0.png` … `pf_samples_4.png`.

![Public Figures — sample images per class (1/5)](../outputs/phase1/pf_samples_0.png)
![Public Figures — sample images per class (2/5)](../outputs/phase1/pf_samples_1.png)
![Public Figures — sample images per class (3/5)](../outputs/phase1/pf_samples_2.png)
![Public Figures — sample images per class (4/5)](../outputs/phase1/pf_samples_3.png)
![Public Figures — sample images per class (5/5)](../outputs/phase1/pf_samples_4.png)

**Visual differences / similarities between classes.** The images are tightly cropped face shots
taken in similar framing. The main differences between identities are *coarse appearance cues* —
hairstyle and hair colour, facial hair, skin tone, face shape and (to a lesser extent) age and
gender presentation. Several identities look quite similar at a glance (e.g. the two Colins, the
two Hughs, and several male actors with short dark hair), which makes identity recognition a hard,
fine-grained task. There is also noticeable *intra-class* variation within each identity (pose,
expression, lighting, background, occasional accessories), which is why a CNN that learns
hierarchical appearance features is better suited than hand-crafted features.

## Question B — Celebrity Faces dataset

### Structure and image counts

The folder layout is `data/Celebrity Faces/<celebrity>/*.jpg` — **11 identities**, one class per
celebrity, with **no predefined train / test split**. These people are different from the 50 in
`Public Figures`, which is what makes the dataset suitable for the later transfer-learning phase.
All 1,200 images are RGB JPEGs; unlike Public Figures their original resolutions vary (202 distinct
sizes, the most common being 474 × 474), so all are resized to a fixed size in the data pipeline.

| # | Class (celebrity) | Images |
|---:|---|---:|
| 1 | Angelina Jolie | 100 |
| 2 | Brad Pitt | 100 |
| 3 | Denzel Washington | 100 |
| 4 | Jennifer Lawrence | 100 |
| 5 | Johnny Depp | 100 |
| 6 | Megan Fox | 100 |
| 7 | Natalie Portman | 100 |
| 8 | Robert Downey Jr | 100 |
| 9 | Sandra Bullock | 100 |
| 10 | Scarlett Johansson | 200 |
| 11 | Tom Hanks | 100 |
| | **Total** | **1,200** |

Ten classes have 100 images each and *Scarlett Johansson* has 200, so the dataset is **imbalanced**
(2× the images for one class); this is why the split for this dataset is stratified. The table is
also saved as `outputs/phase1/02_celebrity_faces_counts.csv`. Five random samples per celebrity
(`outputs/phase1/cf_samples.png`):

![Celebrity Faces — sample images per class](../outputs/phase1/cf_samples.png)

Compared with Public Figures, these images are mostly red-carpet / event photographs with more
variation in pose, lighting, background, clothing and image quality (different resolutions and
aspect ratios), which makes them visually more heterogeneous per class.

## Question C — Splitting method and data loading

### Splitting method

* **Public Figures** already ships with `train` and `test` folders. The original `train` folder
  (17,500 images, 350 per class) is split **80 % / 20 %** into **train / validation** using a
  **stratified** split (`sklearn.model_selection.train_test_split(..., stratify=y,
  random_state=config.SEED)`, with `SEED = 429`). The original `test` folder (4,000 images) is kept
  untouched for the final evaluation. Because the split is stratified and every class has the same
  number of images, every class ends up with exactly **280 train / 70 validation / 80 test**.
* **Celebrity Faces** has no predefined split, so a stratified **70 % / 15 % / 15 %**
  train / validation / test split is created in two steps: first 15 % (180 images) is held out as
  the test set, then the remaining 85 % is divided into train and validation with ratio
  `0.15 / (0.70 + 0.15) = 3/17` (so every class gets 15 test images, 15 validation images and 70
  training images; Scarlett Johansson, with 200 images, gets 30 / 30 / 140). Stratification keeps
  the class proportions identical in every subset (`stratify=y`, `random_state=429`).

Exact file lists for every subset are saved in `outputs/phase1/`
(`public_figures_{train,val,test}.csv` and `celebrity_faces_{train,val,test}.csv`, columns
`path,label,class,split`), so the splits are fully reproducible with the fixed seed.

### Number of images per set

| Dataset | #Classes | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|---:|
| Public Figures | 50 | 14,000 | 3,500 | 4,000 | 21,500 |
| Celebrity Faces | 11 | 840 | 180 | 180 | 1,200 |

Per-class split counts:

* **Public Figures** — all 50 classes have **280 train / 70 validation / 80 test** (full table:
  `outputs/phase1/03_public_figures_split_summary.csv`).
* **Celebrity Faces** — every class has **70 train / 15 validation / 15 test**, except *Scarlett
  Johansson* with **140 / 30 / 30** (full table:
  `outputs/phase1/04_celebrity_faces_split_summary.csv`):

| Class (Celebrity Faces) | Train | Validation | Test |
|---|---:|---:|---:|
| Angelina Jolie | 70 | 15 | 15 |
| Brad Pitt | 70 | 15 | 15 |
| Denzel Washington | 70 | 15 | 15 |
| Jennifer Lawrence | 70 | 15 | 15 |
| Johnny Depp | 70 | 15 | 15 |
| Megan Fox | 70 | 15 | 15 |
| Natalie Portman | 70 | 15 | 15 |
| Robert Downey Jr | 70 | 15 | 15 |
| Sandra Bullock | 70 | 15 | 15 |
| Scarlett Johansson | 140 | 30 | 30 |
| Tom Hanks | 70 | 15 | 15 |

### DataLoaders

A lightweight `ImageListDataset` (PIL RGB image loading + torchvision transforms) feeds standard
PyTorch `DataLoader`s built by `src.data.build_loaders`. The preprocessing pipeline is:

1. `Resize((224, 224))` — all images of both datasets become 224 × 224 pixels;
2. `ToTensor()` — converts to a `3 × 224 × 224` float tensor in `[0, 1]`;
3. `Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])` — scales pixel values to `[-1, 1]`.

The **same transform is used for train, validation and test** in Phases 1–2: **no data
augmentation** is applied at this stage (augmentation, dropout and other regularisation are
introduced in Phase 3 as improvements over the baseline). The loader settings are batch size **32**,
`shuffle=True` for the training set and `shuffle=False` for validation/test, and `num_workers=0`
(safe on Windows and Colab). This gives the following number of batches per epoch:

| Dataset | Train batches | Validation batches | Test batches |
|---|---:|---:|---:|
| Public Figures | 438 | 110 | 125 |
| Celebrity Faces | 27 | 6 | 6 |

A preview of one loaded, normalised training batch (images with their class labels and tensor
shapes) is displayed in `notebooks/project_colab.ipynb` (cell *Question C (continued) — DataLoaders
and a loaded batch*) and in `notebooks/phase1_exploration.ipynb`; the loaded batch has shape
`32 × 3 × 224 × 224` with values in `[-1, 1]`.

### Hand-off to the next phases

The **Public Figures** loaders (`pf_train_loader`, `pf_val_loader`, `pf_test_loader`) are the inputs
of the Phase 2 baseline CNN and the Phase 3 improved CNN. The **Celebrity Faces** loaders
(`cf_train_loader`, `cf_val_loader`, `cf_test_loader`) are kept for the Phase 5 transfer-learning
model.

---

# Phase 2 — CNN baseline: design & training (25 points)

> **Policy update (fair comparison).** Phase 2 now uses the **same training policy as Phase 3**:
> up to **100 epochs** (`config.PHASE2_MAX_EPOCHS = 100`) with early stopping on `val_acc`
> (`min_delta = 0.003`, `patience = 8`, restore the best validation checkpoint). The saved
> numeric snapshot in this Phase 2 section below comes from the earlier 15-epoch run; the
> notebook detects that legacy snapshot from `run_info.json` and retrains Phase 2 on the GPU
> runtime, refreshing all Phase 2 tables/figures and its row in the Phase 2 vs Phase 3
> comparison table.

The Phase 2 model is a small convolutional neural network designed **from scratch** — all weights
are randomly initialised, **no pretrained weights** are used — and trained on the `Public Figures`
training split (50 identities). It deliberately contains **no overfitting-prevention methods** (no
data augmentation, dropout, BatchNorm or weight decay); this makes it a clean baseline that Phase 3
can improve upon.

## Question A — Model architecture and trainable parameter count

### Architecture — `BaselineCNN`

The network takes a `3 × 224 × 224` normalised RGB image and outputs 50 class logits (passed to
`CrossEntropyLoss`, which includes the softmax). It has **7 convolution layers** (all 3 × 3,
padding 1, each followed by ReLU) arranged in **4 blocks**, 2 × 2 max-pooling after every block,
global average pooling, and one linear classifier:

* **Block 1:** Conv 3→32 with **stride 2** + ReLU (224→112), Conv 32→32 + ReLU, MaxPool 2×2
  (→ 32 × 56 × 56).
* **Block 2:** Conv 32→64 + ReLU, Conv 64→64 + ReLU, MaxPool 2×2 (→ 64 × 28 × 28).
* **Block 3:** Conv 64→128 + ReLU, Conv 128→128 + ReLU, MaxPool 2×2 (→ 128 × 14 × 14).
* **Block 4:** single Conv 128→256 + ReLU, MaxPool 2×2 (→ 256 × 7 × 7).
* **Head:** `AdaptiveAvgPool2d((1, 1))` → 256-dimensional vector → `Linear(256 → 50)` logits.

**Why stack two convolutions of the same width?** Each block uses two stacked 3×3 convolutions,
following the VGG design: this gives a 5×5 effective receptive field with fewer parameters than a
single 5×5 convolution, and adds an extra non-linearity before downsampling. The last block uses a
single convolution to keep the model under the 1M parameter limit. (Concretely, two stacked
3 × 3 convolutions with `C` channels use `2 × 9C² = 18C²` weights instead of `25C²` for one
5 × 5 convolution, while the ReLU between them makes the composition more expressive than a single
linear filter.)

**Weight initialisation:** convolution weights use Kaiming normal initialisation
(`fan_out`, ReLU), convolution biases are initialised to zero; the classifier weight uses
`N(0, 0.01)` and its bias is zero.

**Deliberate omissions (baseline constraint):** no BatchNorm, no Dropout, no weight decay, no
data augmentation, no pretrained weights. The model is therefore expected to overfit the training
set — the purpose of Phase 2 is to measure that baseline behaviour.

### Trainable parameter count — 595,026 (< 1,000,000)

Every parameter in the model is trainable (`requires_grad = True`), so total = trainable =
**595,026**, which is below the assignment limit of **1,000,000** (the training code also asserts
`n_params < 1_000_000`). Per-layer breakdown (`outputs/phase2/architecture.txt`):

| Layer | Type | Output shape | Params |
|---|---|---:|---:|
| input | — | 3 × 224 × 224 | 0 |
| `features.0` | Conv2d 3→32, stride 2 | 32 × 112 × 112 | 896 |
| `features.1` | ReLU | 32 × 112 × 112 | 0 |
| `features.2` | Conv2d 32→32 | 32 × 112 × 112 | 9,248 |
| `features.3` | ReLU | 32 × 112 × 112 | 0 |
| `features.4` | MaxPool2d 2×2 | 32 × 56 × 56 | 0 |
| `features.5` | Conv2d 32→64 | 64 × 56 × 56 | 18,496 |
| `features.6` | ReLU | 64 × 56 × 56 | 0 |
| `features.7` | Conv2d 64→64 | 64 × 56 × 56 | 36,928 |
| `features.8` | ReLU | 64 × 56 × 56 | 0 |
| `features.9` | MaxPool2d 2×2 | 64 × 28 × 28 | 0 |
| `features.10` | Conv2d 64→128 | 128 × 28 × 28 | 73,856 |
| `features.11` | ReLU | 128 × 28 × 28 | 0 |
| `features.12` | Conv2d 128→128 | 128 × 28 × 28 | 147,584 |
| `features.13` | ReLU | 128 × 28 × 28 | 0 |
| `features.14` | MaxPool2d 2×2 | 128 × 14 × 14 | 0 |
| `features.15` | Conv2d 128→256 | 256 × 14 × 14 | 295,168 |
| `features.16` | ReLU | 256 × 14 × 14 | 0 |
| `features.17` | MaxPool2d 2×2 | 256 × 7 × 7 | 0 |
| `gap` | AdaptiveAvgPool2d 1×1 | 256 × 1 × 1 | 0 |
| `classifier` | Linear 256→50 | 50 | 12,850 |

**Breakdown by component** (each convolution has `out × in × 3 × 3` weights + `out` biases;
the classifier has `256 × 50` weights + 50 biases):

| Component | Layers | Weights | Biases | Total |
|---|---:|---:|---:|---:|
| Convolution layers (Conv2d) | 7 | 581,472 | 704 | **582,176** |
| Linear classifier (Linear) | 1 | 12,800 | 50 | **12,850** |
| **Total trainable** | **8** | **594,272** | **754** | **595,026** |

Most of the parameters (295,168, about half of the total) are in the last convolution
`features.15` (128→256); the early layers are small because their channel counts are low. All
shapes and counts are computed at runtime by a dummy forward pass in `model_summary_text` and saved
to `outputs/phase2/architecture.txt`.

## Question B — Training settings, history and curves

### Training settings

| Setting | Value |
|---|---|
| Dataset | Public Figures: 14,000 train / 3,500 validation / 4,000 test |
| Input | 3 × 224 × 224, normalised to `[-1, 1]` (mean = std = 0.5) |
| Loss function | Cross-Entropy (`nn.CrossEntropyLoss`) |
| Optimizer | Adam (`lr = 1e-3`, PyTorch default β₁ = 0.9, β₂ = 0.999, ε = 1e-8) |
| Weight decay | 0.0 (no regularisation) |
| Batch size | 32 (438 train batches / 110 validation batches per epoch) |
| Epochs | maximum 100 (`config.PHASE2_MAX_EPOCHS = 100`), early stopping usually ends earlier |
| Random seed | 429 (`random`, NumPy, PyTorch, CUDA) |
| Device | CUDA when available (Colab T4 GPU), otherwise CPU (`device="auto"`) |
| Data augmentation | none (identical train/eval transforms) |
| Dropout / BatchNorm | none |
| LR schedule / early stopping | no LR schedule; early stopping on `val_acc` (`min_delta = 0.003`, `patience = 8`, restore best checkpoint) — same policy as Phase 3 |
| Model selection | after every epoch on the validation split; best checkpoint = highest validation accuracy, ties broken by lower validation loss; best checkpoint restored before test evaluation |
| Checkpoints | `best_model.pt` (best validation epoch) and `last_checkpoint.pt` (latest epoch, supports resuming a disconnected Colab runtime when settings match) |

Training and validation loss/accuracy are recorded after every epoch in
`outputs/phase2/training_history.csv` (columns `epoch, train_loss, train_acc, val_loss, val_acc,
epoch_time_sec`), plotted in `outputs/phase2/training_curves.png`, and the best model is evaluated
on the test set.

### Training history and learning curves

![Baseline CNN — training and validation loss/accuracy curves](../outputs/phase2/training_curves.png)

The saved training history (15 epochs, from the earlier fixed-budget run, in
`outputs/phase2/training_history.csv`) is summarised in the table below; it is refreshed when
Phase 2 is retrained under the unified max-100 early-stopping policy.

| Quantity | Value |
|---|---|
| Best epoch (`run_info.json → best_epoch`) | 12 |
| Best validation accuracy (`best_val_acc`) | **97.66 %** (0.9766) |
| Best validation loss (`best_val_loss`) | **0.1685** |
| Training accuracy at the best epoch | 97.74 % (0.9774) |
| Training loss at the best epoch | 0.0794 |
| Final epoch (15) validation accuracy / loss | 96.20 % / 0.2069 |
| Final epoch (15) training accuracy / loss | 98.21 % / 0.0631 |
| Total training time (`total_training_time_sec`, on a T4 GPU) | 1,080.53 s (≈ 18.0 min) |

### Analysis — train/validation/test behaviour and overfitting

* **Train vs validation behaviour.** At the best epoch (12), training accuracy was **97.74 %**
  (train loss **0.0794**) while validation accuracy was **97.66 %** (validation loss **0.1685**) —
  a train–validation accuracy gap of only **+0.09 pp** at that point. By the final epoch (15),
  training accuracy had risen to **98.21 %** and train loss had dropped to **0.0631**, whereas
  validation accuracy fell to **96.20 %** and validation loss rose to **0.2069** (a final
  train–validation gap of **+2.01 pp**). The validation loss was lowest at epoch 12 and then
  increased, with large epoch-to-epoch spikes (e.g. 0.458 at epoch 10, 0.500 at epoch 13), even
  though training loss kept decreasing. This divergence — falling train loss while validation loss
  rises and becomes unstable — is the expected sign of **overfitting** in the deliberately
  unregularised baseline.
* **Signs of overfitting.** The baseline has no data augmentation, dropout, BatchNorm or weight
  decay by design. Training accuracy continues climbing toward 98 % and training loss keeps
  falling, while validation loss stops improving at epoch 12 and the train–validation gap widens
  from **+0.09 pp** at epoch 12 to **+2.01 pp** at epoch 15. Validation loss is also much noisier
  than training loss (spikes at epochs 10 and 13), showing that the unnormalised network's
  confidence on unseen images is fragile.
* **Validation vs test behaviour.** The best-validation checkpoint (epoch 12) reached **84.70 %**
  test accuracy (test loss **1.2223**), compared with **97.66 %** best validation accuracy
  (validation loss 0.1685). This is a **12.96 pp** validation-to-test drop and roughly a 7.3× higher
  loss on test. Sampling noise on 3,500/4,000 images is only around ±0.5–0.6 pp, so this gap is far
  larger than chance. It reflects a combination of (i) validation-selection optimism — the best
  epoch is the maximum over 15 evaluations on the same validation set — (ii) the test split being
  different/harder, and (iii) overconfident errors of the overfitting baseline. The test number is
  the honest estimate of generalisation.
* **Why this baseline matters.** The isolated high validation score does not translate into test
  performance: the baseline reaches only 84.70 % test accuracy and 84.92 % macro F1 with test loss
  1.2223. This quantifies how much the unregularised CNN overfits and gives the reference point
  that Phase 3 (augmentation, dropout, BatchNorm, weight decay, hyperparameter tuning and longer
  training with early stopping) must improve on.

## Question C — Evaluation on the test set

The best validation checkpoint (epoch 12) is restored and evaluated on the untouched **4,000-image
Public Figures test split** (80 images per class). Predictions are the arg-max of the softmax
probabilities.

### Overall test metrics

| Metric | Value (from `outputs/phase2/metrics.csv`) |
|---|---:|
| Test loss | **1.2223** |
| Accuracy | **84.70 %** (0.8470) |
| Precision (macro) | 86.18 % (0.8618) |
| Recall (macro) | 84.70 % (0.8470) |
| F1-score (macro) | 84.92 % (0.8492) |
| AUC — one-vs-rest (macro) | 99.18 % (0.9918) |
| AUC — one-vs-rest (micro) | 99.15 % (0.9915) |
| Top-5 accuracy | 94.00 % (0.9400) |
| Precision (weighted) | 86.18 % (0.8618) |
| Recall (weighted) | 84.70 % (0.8470) |
| F1-score (weighted) | 84.92 % (0.8492) |

Because the test split is perfectly balanced (80 images per class), the macro and weighted averages
are essentially the same; both are reported in `metrics.csv`. AUC is computed one-vs-rest for each
of the 50 classes and then averaged (macro), alongside the pooled micro-average AUC; top-5 accuracy
checks whether the true identity is among the five highest-probability classes. Per-class
precision, recall, F1-score, support and AUC are saved in `outputs/phase2/per_class_metrics.csv`;
the best class by F1 is **Morgan Freeman** (F1 **94.41 %**, precision 93.83 %, recall 95.00 %) and
the worst is **Lindsay Lohan** (F1 **62.75 %**, precision 51.61 %, recall 80.00 %).

### Confusion matrix

The row-normalised confusion matrix (rows = true class, columns = predicted class; the diagonal is
per-class recall) is shown below (`outputs/phase2/confusion_matrix.png`; raw counts and
row-normalised values are also saved as `confusion_matrix.csv` and
`confusion_matrix_normalized.csv`):

![Baseline CNN — test confusion matrix (row-normalised)](../outputs/phase2/confusion_matrix.png)

The most frequent confusions are saved in `outputs/phase2/top_confusions.csv` (top 15 off-diagonal
cells); the five largest are:

| True class | Predicted class | Count |
|---|---|---:|
| Sharon Stone | Lindsay Lohan | 9 |
| Miley Cyrus | Lindsay Lohan | 9 |
| Eva Mendes | Lindsay Lohan | 8 |
| Hugh Grant | Orlando Bloom | 6 |
| Mel Gibson | Simon Cowell | 5 |

### ROC curves

One-vs-rest ROC curves for all 50 classes (faint lines) with the macro-average and micro-average
curves highlighted (`outputs/phase2/roc_curves.png`):

![Baseline CNN — test ROC curves (one-vs-rest)](../outputs/phase2/roc_curves.png)

Macro-average AUC = **0.9918**; micro-average AUC = **0.9915**. The classes with the lowest
one-vs-rest AUC are **Halle Berry** (0.9664), **Uma Thurman** (0.9798) and **Jessica Alba**
(0.9799), followed closely by Jennifer Lopez and Miley Cyrus (0.9805) — see
`outputs/phase2/per_class_metrics.csv`.

### Sample test images with true vs predicted labels

The figure below shows 8 randomly chosen correctly classified test images and the 8 most confident
misclassifications (or fewer if there are fewer errors). Each title shows the true label, the
predicted label and the prediction confidence; **green** titles are correct predictions and
**red** titles are misclassifications (`outputs/phase2/sample_predictions.png`):

![Baseline CNN — sample test predictions](../outputs/phase2/sample_predictions.png)

The 12 most confident misclassifications are also shown separately in
`outputs/phase2/misclassified.png`:

![Baseline CNN — most confident misclassifications](../outputs/phase2/misclassified.png)

The figure `outputs/phase2/misclassified_reference.png` pairs each of the 8 most confident
misclassified test images with an example image of the person the model predicted
(`Predicted person example: <name>`), making each confusion visually clear.  The notebook
rebuilds this figure from the saved `test_predictions.csv` even when `RERUN_TRAINING = False`.

All 4,000 per-sample predictions (image path, true label, predicted label, confidence, correct
flag) are saved in `outputs/phase2/test_predictions.csv`.

### Analysis — evaluation behaviour and most confused classes

* **Overall behaviour.** The baseline reaches **84.70 %** test accuracy, macro F1 **84.92 %**,
  macro AUC **0.9918** and top-5 accuracy **94.00 %** (test loss **1.2223**). Compared with its
  97.66 % best validation accuracy this is a **12.96 pp drop**, indicating substantial selection
  optimism and overfitting. With 50 balanced classes, chance accuracy is 2 %, so the baseline
  clearly learns identity-discriminative features even without regularisation — but it does not
  generalise nearly as well as its validation peak suggests.
* **Most confused classes.** The largest off-diagonal confusion cells are
  **Sharon Stone → Lindsay Lohan** (9 images), **Miley Cyrus → Lindsay Lohan** (9),
  **Eva Mendes → Lindsay Lohan** (8), **Hugh Grant → Orlando Bloom** (6) and
  **Mel Gibson → Simon Cowell** (5). The classes with the lowest recall are **Uma Thurman**
  (71.25 %), **Meryl Streep** (71.25 %), **Halle Berry** (72.50 %) and **Miley Cyrus**
  (72.50 %). Lindsay Lohan acts as a strong "attractor": she has high recall (80.00 %) but very
  low precision (51.61 %) and the worst F1 (62.75 %), because many other female identities are
  mistakenly predicted as her. Likely causes are visual similarity between certain identities
  (hairstyle, facial hair, age/gender presentation — see the Phase 1 observations), large
  intra-class variation in pose/lighting/expression, and the small resolution of some faces.
* **Precision / recall / F1 trade-off.** Classes with low precision but high recall (e.g.
  Lindsay Lohan: precision 51.61 %, recall 80.00 %; Drew Barrymore: precision 67.33 %, recall
  85.00 %) versus high precision but low recall (e.g. Uma Thurman: precision 93.44 %, recall
  71.25 %; Meryl Streep: precision 82.61 %, recall 71.25 %) show asymmetric confusion patterns.
  Macro and weighted metrics are essentially identical because the test set is balanced.
* **ROC-AUC.** Macro AUC (0.9918) is much higher than top-1 accuracy (84.70 %): one-vs-rest AUC
  only requires the true class's probability to rank above the other 49 classes for each positive
  image, whereas accuracy requires the true class to be the single arg-max. The model usually
  assigns the correct identity a high probability, but occasionally loses the final arg-max to a
  lookalike; this hurts top-1 accuracy much more than ranking AUC. Top-5 accuracy (94.00 %) reflects
  the same ranking quality: the true identity is in the top five for 94 % of test images. The
  lowest-AUC classes (Halle Berry 0.9664, Uma Thurman 0.9798, Jessica Alba 0.9799) are the ones
  whose probability scores are least separable.
* **Connection to Phase 3.** The validation-loss instability, widening train–validation gap and
  large validation–test drop above motivate the Phase 3 improvements: BatchNorm, dropout,
  training-only augmentation, weight decay, hyperparameter tuning, and longer training with
  best-checkpoint restoration / early stopping.

---

# Phase 3 — Model improvement & hyperparameter tuning (20 points)

The Phase 2 baseline deliberately omitted all regularisation and overfit: its validation loss
started rising after epoch 12, and its best-validation checkpoint reached only 84.70 % test
accuracy (with 1.2223 test loss) despite 97.66 % validation accuracy. Phase 3 improves the model
with **BatchNorm**, **Dropout**, **training-only data augmentation**, **weight decay** and longer
training with **best-checkpoint restoration / early stopping**, then performs a **mandatory
hyperparameter-tuning comparison of six configurations** (E1–E6). Every experiment is trained on
the training split and evaluated on the validation split; the best validation checkpoint (highest
`val_acc`, ties broken by lower `val_loss`) is selected, and the winning model is evaluated once on
the untouched test set with the same metrics as Phase 2. This section reports the settings, the
six-experiment table, training/validation curves, test evaluation of the final model, and a
comparison with the Phase 2 baseline.

## Question A — Model improvements and tuning setup

### `ImprovedCNN` architecture and trainable parameter count

`ImprovedCNN` keeps the **exact same 7-convolution/4-block backbone** as `BaselineCNN` (3×3
convolutions, ReLU, 2×2 max-pooling, global average pooling, one 256→50 linear classifier; from
scratch, no pretrained weights) and adds:

1. **`BatchNorm2d` after every one of the 7 convolutions** (before ReLU): `Conv2d → BatchNorm2d →
   ReLU`. For each channel `c`, BatchNorm normalises its values over the current mini-batch and
   spatial positions (`N × H × W`) to zero mean and unit variance,
   `x̂ = (x − μ_c) / sqrt(σ_c² + ε)`, then applies a learnable per-channel affine transform
   `y = γ_c · x̂ + β_c`. `γ` (scale) is initialised to 1 and `β` (shift) to 0; they let the network
   undo or reshape the normalisation if useful. During training the statistics come from the
   current batch (and running estimates are updated); during evaluation (`model.eval()`) the
   stored running mean/variance buffers are used, so predictions are deterministic and
   batch-independent. The running statistics are buffers, not trainable parameters.
2. **Configurable Dropout** with `p = 0.3`: **`Dropout2d(0.3)` after each of the four pooling
   blocks** and **`Dropout(0.3)` after global average pooling, before the linear classifier**.
   `Dropout2d` zeroes entire feature-map channels (all spatial locations of a channel)
   independently per sample; the final `Dropout` zeroes individual entries of the 256-dimensional
   feature vector. A new random mask is drawn on every training forward pass, and surviving
   activations are scaled by `1/(1−p) ≈ 1.43` (inverted dropout). At evaluation time dropout is
   the identity (nothing is dropped or scaled). Dropout has **no trainable parameters**. Setting
   `dropout = 0.0` (experiment E2) removes all dropout layers.

The BatchNorm parameter expansion is exact: the 7 BatchNorm layers have channel widths
`32, 32, 64, 64, 128, 128, 256` = 704 channels in total, each with one `γ` and one `β`, giving
`2 × 704 = 1,408` trainable parameters. Therefore:

| Component | Layers | Weights | Biases | Total trainable |
|---|---:|---:|---:|---:|
| Convolution layers (Conv2d) | 7 | 581,472 | 704 | 582,176 |
| BatchNorm layers (BatchNorm2d) | 7 | 704 (γ) | 704 (β) | 1,408 |
| Linear classifier (Linear 256→50) | 1 | 12,800 | 50 | 12,850 |
| **Total (`ImprovedCNN`)** | **15** | **594,976** | **1,458** | **596,434** |

`596,434 = 595,026 (baseline) + 1,408 (BatchNorm)`, which is still below the **1,000,000**
trainable-parameter limit (checked at runtime in `src/phase3.py`). Dropout adds zero parameters.
Per-layer architecture tables are saved for each experiment in
`outputs/phase3/experiments/<name>/architecture.txt` and for the final model in
`outputs/phase3/architecture.txt`.

**Other improvements applied in training:**

* **Training-only data augmentation** (`src/data.py`): `RandomHorizontalFlip(p=0.5)`,
  `RandomRotation(degrees=8)` and `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`.
  Validation and test transforms remain the clean Phase 1 pipeline (`Resize(224,224)` → `ToTensor`
  → `Normalize(mean=0.5, std=0.5)`), so evaluation is always on unaugmented images. E6 disables
  augmentation for the training split only.
* **Weight decay** `1e-4` in the optimizer (coupled L2 regularisation added to the update for both
  Adam and SGD) to penalise large weights. This is active in all six experiments.
* **Longer training with best-checkpoint restoration / early stopping** instead of stopping after
  the short 15-epoch Phase 2 budget (see the policy subsection below).
* **Optimisers and base learning rates.** Adam maintains per-parameter first and second moment
  estimates `m` and `v` and uses an effective step size `lr · m̂ / (√v̂ + ε)`: the base `lr` is one
  global scalar, but Adam adapts the effective step per parameter and over time. SGD with momentum
  0.9 (`v ← 0.9·v + g`, `θ ← θ − lr·v`) is **not** adaptive: every parameter uses the same scalar
  `lr`; momentum only smooths the gradient. No learning-rate scheduler is used (the base `lr` is
  constant during a run). That is why the SGD experiment uses a 10× larger base learning rate
  (`1e-2` vs Adam's `1e-3`). Weight decay is multiplied by `lr` in either optimiser's update.
* **Loss and evaluation:** `nn.CrossEntropyLoss`; same `SEED = 429`, same Public Figures
  train/validation/test split as Phases 1–2 (14,000 / 3,500 / 4,000 images), 224×224 RGB inputs,
  batch size 32 unless varied (E5: 64), CUDA on Colab T4.

### Hyperparameter tuning configurations (six experiments)

All six experiments use `ImprovedCNN`, seed 429, Cross-Entropy loss and the same data split; E1 is
the reference recipe and E2–E6 each change one factor around E1. The experiment names encode their
settings: `bn` = BatchNorm always on, `drop0.3` = dropout probability 0.3, `aug` = augmentation
on, `adam`/`sgd` = optimizer, `lr1e-3`/`lr3e-4` = base learning rate, `batch64` = batch size 64,
and `no_dropout`/`no_augmentation` denote the corresponding ablation.

| Experiment | What changes vs E1 | Optimizer | LR | Batch | Dropout | Weight decay | Augmentation |
|---|---|---|---:|---:|---:|---:|---|
| **E1** `E1_bn_drop0.3_aug_adam_1e-3` | Reference improved configuration | Adam | 1e-3 | 32 | 0.3 | 1e-4 | On |
| **E2** `E2_no_dropout` | Dropout removed (ablation) | Adam | 1e-3 | 32 | 0.0 | 1e-4 | On |
| **E3** `E3_adam_lr3e-4` | Lower learning rate (3.3× smaller) | Adam | 3e-4 | 32 | 0.3 | 1e-4 | On |
| **E4** `E4_sgd_lr1e-2` | Optimizer switched to SGD + momentum 0.9 (with its own matching LR) | SGD | 1e-2 | 32 | 0.3 | 1e-4 | On |
| **E5** `E5_batch64` | Batch size doubled | Adam | 1e-3 | 64 | 0.3 | 1e-4 | On |
| **E6** `E6_no_augmentation` | Data augmentation removed (ablation) | Adam | 1e-3 | 32 | 0.3 | 1e-4 | Off |

All six use the `ImprovedCNN` backbone with BatchNorm; the "methods" column for reporting is
therefore: E1/E3/E4/E5 — *BatchNorm, Dropout(p=0.3), Augmentation (flip/rot/jitter), Weight
decay(1e-4)*; E2 — *BatchNorm, Augmentation (flip/rot/jitter), Weight decay(1e-4)*; E6 —
*BatchNorm, Dropout(p=0.3), Weight decay(1e-4)*. Note that E4 changes both the optimizer and its
learning rate relative to E1, so it is not a pure "Adam vs SGD" comparison.

### Unified early-stopping training policy

**Selection rule (same as Phase 2):** after every epoch the model is evaluated on validation; the
best checkpoint is the epoch with the **highest validation accuracy**, ties broken by **lower
validation loss**, and that checkpoint is restored before evaluating on test.

**Early stopping (standard criterion).** Following Prechelt (1998), *Early Stopping — But When?*
(and the standard Keras `EarlyStopping` / PyTorch Lightning `EarlyStopping` semantics), the
project code applies one unified policy to **Phase 2 and all six Phase 3 experiments, including
`E2_no_dropout`**:
maximum **100 epochs** (`config.PHASE3_MAX_EPOCHS = 100` for Phase 3 and
`config.PHASE2_MAX_EPOCHS = 100` for Phase 2), monitor **`val_acc`**, stop when
`val_acc` has not improved by at least **`min_delta = 0.003`** (0.3 percentage points) for
**`patience = 8`** consecutive epochs, and restore the best validation checkpoint. Phase 2 uses
the exact same dictionary (`config.PHASE2_EARLY_STOPPING = dict(config.PHASE3_EARLY_STOPPING)`),
so the baseline vs improved comparison is trained under identical rules. The thresholds
are deliberately calibrated to be softer than a strict criterion so runs stop **before 100 epochs
and near the saved epoch counts**: replaying the saved validation-accuracy curves with this rule
would stop at approximately **E1 75 / E2 21 / E3 87 / E4 86 / E5 65 / E6 58** epochs (E6 would
already stop at epoch 58 inside its saved 60-epoch history). E2 is not special-cased: its saved
15-epoch checkpoint continues from epoch 15 under the same policy if training is resumed.

**Saved snapshot note.** The six result histories in this report are the saved final snapshot
under `outputs/phase3/` (also stored as `phase3_extended` on Colab/Drive). They were trained under
earlier per-experiment budgets — **E1 70 / E2 15 / E3 80 / E4 80 / E5 60 / E6 60 epochs** — and
all six are marked `stopped_early = false` in the snapshot metadata (the early-stopping rule had
not triggered under those earlier budgets; E2 was the earlier 15-epoch pilot). The unified
max-100 early-stopping policy above is the current code policy and is used when training/resuming
(`RERUN_TRAINING = True` in the notebook); the default notebook mode (`RERUN_TRAINING = False`)
loads the saved snapshot without retraining. No weights or test artifacts were retrained when the
softer early-stopping thresholds were calibrated. Phase 2 uses the same policy
(`PHASE2_MAX_EPOCHS = 100`, `PHASE2_EARLY_STOPPING = PHASE3_EARLY_STOPPING`); a legacy 15-epoch
Phase 2 snapshot is detected by `artifacts.phase2_policy_is_current` and retrained/resumed under
the unified policy by the notebook (an old 15-epoch checkpoint continues from epoch 15).

## Question B — Training and validation results

### Six-experiment comparison table (validation results and settings)

Every experiment was trained on the 14,000-image train split and evaluated on the 3,500-image
validation split. The table reports the required settings (optimizer, learning rate, batch size,
dropout rate, methods used) and the **best validation accuracy** (selection criterion), together
with the best epoch, saved epoch count, validation loss and test accuracy/loss for completeness.

| Exp | Optimizer | LR | Batch | Dropout | Methods (all ImprovedCNN) | Saved epochs (best) | Best val acc | Best val loss | Test acc | Test loss |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **E1** `E1_bn_drop0.3_aug_adam_1e-3` | Adam | 1e-3 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 70 (70) | 96.49 % | 0.1472 | **93.48 %** | **0.2603** |
| **E2** `E2_no_dropout` | Adam | 1e-3 | 32 | 0.0 | BatchNorm, Augmentation, Weight decay 1e-4 | 15 (13) | 96.11 % | 0.1536 | 90.33 % | 0.3483 |
| **E3** `E3_adam_lr3e-4` | Adam | 3e-4 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 80 (79) | 94.97 % | 0.1992 | 91.68 % | 0.3144 |
| **E4** `E4_sgd_lr1e-2` | SGD (mom 0.9) | 1e-2 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 80 (78) | 94.80 % | 0.2064 | 92.03 % | 0.3024 |
| **E5** `E5_batch64` | Adam | 1e-3 | 64 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 60 (58) | 95.77 % | 0.1483 | 92.18 % | 0.2823 |
| **E6** `E6_no_augmentation` | Adam | 1e-3 | 32 | 0.3 | BatchNorm, Dropout 0.3, Weight decay 1e-4 | 60 (60) | **98.66 %** | **0.0672** | 93.20 % | 0.2726 |

Supporting training statistics (train accuracy at the best epoch, train–validation gap, and time):

| Exp | Train acc at best | Best-epoch train–val gap | Final-epoch train–val gap (`train_val_gap`) | Training time |
|---|---:|---:|---:|---:|
| **E1** | 84.16 % | −12.33 pp | −12.33 pp | 7,276.26 s ≈ 2.02 h |
| **E2** | 97.32 % | **+1.21 pp** | **+5.36 pp** | 1,390.85 s ≈ 0.39 h |
| **E3** | 81.44 % | −13.53 pp | −12.45 pp | 7,685.04 s ≈ 2.13 h |
| **E4** | 81.36 % | −13.44 pp | −13.25 pp | 7,535.81 s ≈ 2.09 h |
| **E5** | 85.91 % | −9.86 pp | −13.33 pp | 5,718.09 s ≈ 1.59 h |
| **E6** | 90.84 % | −7.81 pp | −7.81 pp | 4,328.47 s ≈ 1.20 h |

**Selection by validation accuracy:** `E6_no_augmentation` has the best validation accuracy
(**98.66 %**) and best validation loss (**0.0672**), so it is the Phase 3 winner and its best
checkpoint (epoch 60) is evaluated on the test set (Question C). By the protocol, model selection
uses validation only. It is worth noting that `E1` has the highest test accuracy (**93.48 %**) and
lowest test loss (**0.2603**) in the saved grid; the difference between E1 and E6 on test is only
0.28 pp (≈ 11 of 4,000 images) with one seed, so the validation–test disagreement is within noise
and both models strongly beat the baseline.

![Phase 3 — best validation accuracy of the six tuning experiments](../outputs/phase3/experiments_summary.png)

### Learning curves of the winning model

The best experiment (E6) training/validation loss and accuracy curves are shown below
(`outputs/phase3/training_curves.png`; each individual experiment's curves are saved under
`outputs/phase3/experiments/<name>/training_curves.png`):

![Phase 3 final model (E6_no_augmentation) — training and validation curves](../outputs/phase3/training_curves.png)

The training set was evaluated in `model.train()` mode (dropout active), while validation was
evaluated in `model.eval()` mode (dropout off); E6 has augmentation off, so its negative
train–validation accuracy gap (−7.81 pp) is due to dropout being active during the training
measurement. Both train and validation loss keep improving through epoch 60, reaching 0.0672
validation loss and 98.66 % validation accuracy at epoch 60.

### What each experiment shows

* **E2 (no dropout) — fast early learner, but overfits.** E2 learns fastest in the first 15 epochs
  and wins an early screening (val 96.11 % at epoch 13), reaching 97.32 % training accuracy at
  that epoch (a **+1.21 pp** train–validation gap — the only positive best-epoch gap in the grid).
  After epoch 13 it degrades: by epoch 15 validation accuracy falls to **92.60 %**, validation
  loss rises from 0.1536 to **0.2483**, and training accuracy climbs to **97.96 %** (final
  train–validation gap **+5.36 pp**). Its selected epoch-13 checkpoint reaches only **90.33 %**
  test accuracy with **0.3483** test loss — the lowest test accuracy and highest test loss of the
  six. This is direct evidence that dropout helps control overfitting; the comparison is not
  perfectly epoch-matched in the saved snapshot because E2 comes from the earlier 15-epoch pilot
  (with the unified policy it resumes from epoch 15 under the same rule as the others).
* **E1 (reference: BatchNorm + Dropout 0.3 + augmentation + weight decay) — slow due to strong
  regularisation, best test accuracy.** At its best epoch (70, also the last saved epoch) it
  reaches **96.49 %** validation accuracy, 0.1472 validation loss, **93.48 %** test accuracy and
  **0.2603** test loss (macro F1 93.51 %, macro AUC 0.9989, top-5 98.50 %). Its training accuracy
  at that epoch is only 84.16 % versus 96.49 % validation (gap −12.33 pp), which is expected: the
  training measurement runs with dropout active and augmented images, whereas validation runs on
  clean images with dropout disabled. It was still improving at epoch 70.
* **E3 (Adam, lr 3e-4) — slower convergence; earlier poor score was under-training.** At 15
  epochs E3 was at only 43.89 % validation accuracy; after 80 epochs it reaches **94.97 %**
  validation accuracy at epoch 79 (best val loss 0.1992) and **91.68 %** test accuracy (test loss
  0.3144, macro F1 91.68 %, AUC 0.9984). It still trails E1 (96.49 % val / 93.48 % test) after
  more epochs: a 3.3× smaller base learning rate makes progress slower, so within this budget it
  is under-trained rather than worse in capacity. Its final-epoch train–validation gap is −12.45 pp
  (dropout/augmentation active).
* **E4 (SGD, lr 1e-2, momentum 0.9) — slower and roughly E3-level; confounded with learning
  rate.** 31.29 % validation accuracy at epoch 15 → **94.80 %** at epoch 78 after 80 epochs, with
  **92.03 %** test accuracy (test loss 0.3024, macro F1 92.01 %, AUC 0.9986). Because E4 changes
  both the optimizer and the learning rate relative to E1, the fair conclusion is that SGD with
  momentum and this learning rate needs many more epochs to catch up, not that SGD is inherently
  worse than Adam. Its final-epoch train–validation gap is −13.25 pp.
* **E5 (batch 64) — works with more epochs, slightly below E1.** 64.23 % validation accuracy at
  epoch 15 → **95.77 %** at epoch 58 (val loss 0.1483) and **92.18 %** test accuracy (test loss
  0.2823, macro F1 92.19 %, AUC 0.9987). Doubling the batch size halves the number of optimizer
  updates per epoch, so learning is slower early; validation also wobbles late (95.77 % at epoch 58
  → 95.09 % at epoch 60, the end of its saved 60-epoch history). It is reasonably close to E1 but
  slightly below it on both validation and test. Final-epoch train–validation gap −13.33 pp.
* **E6 (no augmentation) — validation winner; marginally behind E1 on test.** With augmentation
  removed but dropout still active (p=0.3), E6 reaches **98.66 %** validation accuracy, **0.0672**
  validation loss, **93.20 %** test accuracy and **0.2726** test loss (macro F1 93.21 %, macro AUC
  0.9987, top-5 97.85 %) at epoch 60. It is the cheapest long run (~1.20 h) and has a negative
  train–validation gap (−7.81 pp) due to dropout. The validation set prefers the unaugmented
  training distribution (clean images, like validation/test), while test performance is
  essentially tied with E1 (0.28 pp lower for E6). This is a useful nuance: augmentation helps
  slightly on the clean test distribution, but removing it did not cause overfitting here because
  dropout and weight decay still regularise the model.

### Comparison with the Phase 2 baseline and what helped

| Model | Best epoch | Best val acc | Best val loss | Test loss | Test acc | Precision (macro) | Recall (macro) | F1 (macro) | AUC (macro OvR) | AUC (micro OvR) | Top-5 acc | Trainable params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BaselineCNN (Phase 2)** | 12 | 97.66 % | 0.1685 | 1.2223 | 84.70 % | 86.18 % | 84.70 % | 84.92 % | 0.9918 | 0.9915 | 94.00 % | 595,026 |
| **ImprovedCNN (Phase 3 winner: E6)** | 60 | **98.66 %** | **0.0672** | **0.2726** | **93.20 %** | **93.39 %** | **93.20 %** | **93.21 %** | **0.9987** | **0.9988** | **97.85 %** | 596,434 |

**Improvements of the selected Phase 3 model over Phase 2:**

* **Test accuracy:** 84.70 % → **93.20 %** = **+8.50 pp** (≈ 340 more correctly classified images
  out of 4,000).
* **Macro F1:** 84.92 % → **93.21 %** = **+8.29 pp**.
* **Macro AUC:** 0.9918 → **0.9987** = **+0.0069**; micro AUC 0.9915 → 0.9988.
* **Top-5 accuracy:** 94.00 % → **97.85 %** = **+3.85 pp**.
* **Test loss:** 1.2223 → **0.2726** (≈ 78 % lower); **validation loss:** 0.1685 → **0.0672**
  (≈ 60 % lower); **validation accuracy:** 97.66 % → **98.66 %** (+1.00 pp).
* **Validation–test gap:** 12.96 pp → **5.46 pp** (reduced by 7.50 pp).
* All six Phase 3 configurations beat the baseline on **test accuracy** (90.33–93.48 % vs
  84.70 %, gains of +5.63 to +8.78 pp). Five of the six have lower validation accuracy than the
  baseline's optimistic 97.66 % peak, which again shows how noisy/optimistic the validation
  maximum is; E6 improves both validation and test.

**What helped and how overfitting changed:**

* **Regularisation and augmentation.** The baseline had no regularisation; its validation loss
  became unstable and rose after epoch 12, and its best checkpoint lost 12.96 pp on test. The
  improved models add BatchNorm, dropout 0.3 (except E2), training-only augmentation (except E6)
  and weight decay 1e-4. Five of the six experiments show **negative train–validation gaps**
  because dropout and augmentation make the training measurement harder than the clean validation
  measurement; more importantly, their test accuracies are 5.6–8.8 pp higher and their test
  losses are much lower than the baseline (0.26–0.35 vs 1.2223). The best models (E6, E1, E5 and
  E2) also have lower validation loss than the baseline (0.0672–0.1536 vs 0.1685).
* **Dropout specifically.** E2 (`dropout = 0`) is the only experiment with a positive
  train–validation gap (+1.21 pp at best epoch, +5.36 pp at the final epoch), validation degrades
  after epoch 13, and it has the worst Phase 3 test performance (90.33 %). Comparing E2 with E1
  (dropout 0.3) supports dropout as an effective regulariser; the epoch-budget caveat is noted
  above.
* **Augmentation.** Comparing E6 (off) with E1 (on): E6 has much higher validation accuracy/lower
  validation loss, while E1 is marginally better on test (93.48 % vs 93.20 %) and test loss
  (0.2603 vs 0.2726); the difference is within single-seed noise. Augmentation likely helped
  slightly on the clean test distribution, while dropout/weight decay preserved generalisation
  even without it.
* **Longer training + best-checkpoint restoration.** The 15-epoch screening was misleading:
  E3/E4/E5 were at only 31–64 % validation accuracy after 15 epochs and rose to 94.8–95.8 % with
  60–80 epochs. The 15-epoch ranking mostly measured convergence speed, not final quality. E2's
  rise to 96.11 % at epoch 13 followed by a fall to 92.60 % at epoch 15 shows why saving and
  restoring the best validation checkpoint (and early stopping on `val_acc`) matters.
* **What this grid cannot attribute.** BatchNorm and weight decay are identical in all six
  experiments and were never individually ablated, so their separate contributions are not
  measured here (both are standard stabilising/regularising choices and the whole improved recipe
  is far better than the unregularised baseline). Only one seed was used, so small differences
  (E1 vs E6 on test, E3 vs E4) are within run-to-run noise. The saved histories used earlier
  per-experiment budgets (70/15/80/80/60/60), not an identical epoch budget for every run, and E4
  changes both optimizer and learning rate; the comparisons above are interpreted with these
  limitations in mind.

## Question C — Evaluation of the final Phase 3 model on the test set

Model selection by validation accuracy chose **`E6_no_augmentation`** (best validation accuracy
98.66 %, validation loss 0.0672, epoch 60). Its best checkpoint is restored and evaluated on the
same untouched **4,000-image Public Figures test split** (80 images per class); predictions are
the arg-max of the softmax probabilities.

### Overall test metrics

| Metric | Value (from `outputs/phase3/metrics.csv`) |
|---|---:|
| Test loss | **0.2726** |
| Accuracy | **93.20 %** (0.9320) |
| Precision (macro) | 93.39 % (0.9339) |
| Recall (macro) | 93.20 % (0.9320) |
| F1-score (macro) | 93.21 % (0.9321) |
| AUC — one-vs-rest (macro) | **99.87 %** (0.9987) |
| AUC — one-vs-rest (micro) | 99.88 % (0.9988) |
| Top-5 accuracy | **97.85 %** (0.9785) |
| Precision (weighted) | 93.39 % (0.9339) |
| Recall (weighted) | 93.20 % (0.9320) |
| F1-score (weighted) | 93.21 % (0.9321) |

Per-class metrics are saved in `outputs/phase3/per_class_metrics.csv`. The best classes by F1 are
**Simon Cowell** (98.77 %, recall 100 %) and **Mel Gibson** (98.77 %, recall 100 %), followed by
Will Smith (97.56 %), Lucy Liu (97.50 %), Barack Obama (97.47 %) and Morgan Freeman (97.47 %).
The worst classes by F1 are **Lindsay Lohan** (80.75 %, precision 80.25 %, recall 81.25 %),
**Jennifer Lopez** (83.83 %, precision 80.46 %, recall 87.50 %) and **Jessica Simpson**
(86.75 %, precision 83.72 %, recall 90.00 %). Lindsay Lohan's F1 improved from 62.75 % in Phase 2
to 80.75 % in Phase 3, although she remains the hardest class; her precision/recall are now much
more balanced.

### Confusion matrix

![Phase 3 final model — test confusion matrix (row-normalised)](../outputs/phase3/confusion_matrix.png)

Raw counts and row-normalised values are in `outputs/phase3/confusion_matrix.csv` and
`confusion_matrix_normalized.csv`. The top five off-diagonal confusions
(`outputs/phase3/top_confusions.csv`) are:

| True class | Predicted class | Count |
|---|---|---:|
| Halle Berry | Jennifer Lopez | 6 |
| Miley Cyrus | Lindsay Lohan | 5 |
| Lindsay Lohan | Jennifer Aniston | 5 |
| Sharon Stone | Nicole Kidman | 4 |
| Renee Zellweger | Nicole Kidman | 4 |

Compared with the baseline, the largest error cell dropped from 9 images to 6, the errors are more
spread out, and Lindsay Lohan is no longer the dominant attractor.

### ROC curves

![Phase 3 final model — test ROC curves (one-vs-rest)](../outputs/phase3/roc_curves.png)

Macro-average AUC = **0.9987**; micro-average AUC = **0.9988**. The classes with the lowest
one-vs-rest AUC are **Halle Berry** (0.9934), **Renee Zellweger** (0.9939) and **Lindsay Lohan**
(0.9955). Even the lowest class AUC is now above the baseline's lowest (Halle Berry 0.9664).

### Sample test images with true vs predicted labels

The correctly classified samples and the most confident misclassifications for the final model
(`outputs/phase3/sample_predictions.png`; green = correct, red = wrong, titles include confidence):

![Phase 3 final model — sample test predictions](../outputs/phase3/sample_predictions.png)

The most confident misclassifications separately (`outputs/phase3/misclassified.png`):

![Phase 3 final model — most confident misclassifications](../outputs/phase3/misclassified.png)

All 4,000 per-sample predictions (path, true label, predicted label, confidence, correct flag) are
saved in `outputs/phase3/test_predictions.csv`.  For the misclassified samples,
`outputs/phase3/misclassified_reference.png` shows each true test image (left) next to an example
image of the **predicted person** (right), and the notebook displays it in the sample-predictions
cell (rebuilding it from `test_predictions.csv` if the snapshot predates this figure).

### Analysis — evaluation behaviour and most confused classes

* **Overall behaviour.** The final model reaches **93.20 %** test accuracy, macro precision
  **93.39 %**, macro recall **93.20 %**, macro F1 **93.21 %**, macro AUC **0.9987** and top-5
  accuracy **97.85 %** (test loss **0.2726**). Compared with its 98.66 % best validation accuracy,
  the **5.46 pp** validation–test gap is much smaller than the baseline's 12.96 pp gap, though it
  is still partly due to selecting the best epoch on the same 3,500-image validation set. The test
  set was never used to choose the model; its 4,000-image result is the honest generalisation
  estimate. Against Phase 2, the final model improves test accuracy by +8.50 pp, macro F1 by
  +8.29 pp, top-5 accuracy by +3.85 pp and macro AUC by +0.0069, while cutting test loss from
  1.2223 to 0.2726.
* **Most confused classes.** The largest confusion cells are **Halle Berry → Jennifer Lopez** (6
  images), **Miley Cyrus → Lindsay Lohan** (5), **Lindsay Lohan → Jennifer Aniston** (5),
  **Sharon Stone → Nicole Kidman** (4) and **Renee Zellweger → Nicole Kidman** (4). The lowest
  recall classes are **Lindsay Lohan** (81.25 %), **Halle Berry** (82.50 %) and **Jessica Alba**
  (85.00 %); the lowest F1 classes are Lindsay Lohan (80.75 %), Jennifer Lopez (83.83 %) and
  Jessica Simpson (86.75 %). Errors are concentrated among visually similar female identities,
  consistent with the Phase 1 observation that hairstyle, age/gender presentation and face shape
  are the main cues and several identities look alike; the improved optimisation and regularisation
  reduce but do not eliminate these lookalike confusions. Some
  classes show asymmetric precision/recall, e.g. Nicole Kidman has very high recall (98.75 %) but
  lower precision (84.04 %), meaning she attracts other identities; Simon Cowell and Mel Gibson
  have 100 % recall with 97.56 % precision.
* **ROC-AUC and top-5.** Macro AUC (0.9987) is again much higher than top-1 accuracy (93.20 %)
  because one-vs-rest AUC measures ranking of each class against the other 49 classes over all
  thresholds, not whether the true class is the single arg-max. Confusions are typically swaps
  between two lookalikes while the true identity still ranks above the remaining 48 classes; hence
  AUC stays near 1 and top-5 accuracy is 97.85 %. It does not contradict the 6.8 % top-1 error
  rate — it shows that when the model errs, its second choice is often another visually similar
  celebrity rather than a random class. The same 4,000-image test set is used here for the final
  model and for the Phase 2 baseline in the comparison above.
* **Comparison with Phase 2 error patterns.** The baseline's top confusions were Sharon Stone /
  Miley Cyrus (9 images each) and Eva Mendes (8) → Lindsay Lohan, and its worst F1 was Lindsay Lohan
  (62.75 %). In Phase 3 the largest cell is 6 images and Lindsay Lohan's F1 is 80.75 %. The
  improved model also raises macro AUC from 0.9918 to 0.9987 and top-5 accuracy from 94.00 % to
  97.85 %, showing better ordering of the correct identity even when the top-1 prediction is a
  lookalike. Because E1 and E6 differ by only 0.28 pp on test (≈11 images) with one seed,
  E1's slightly higher test accuracy should not be over-interpreted; the validation-selected E6
  is the model reported as the final Phase 3 model per the protocol.

---

# Phase 4 — Model interpretation (10 points)

This phase interprets the **saved best Phase 3 model** (`ImprovedCNN`, experiment
`E6_no_augmentation`, 596,434 trainable parameters, best epoch 60, validation accuracy 98.66 %,
test accuracy 93.20 %) **without retraining and without modifying its weights**.
`src.phase4.run_phase4` loads `outputs/phase3/best_model.pt`, runs the model in evaluation mode
and writes all interpretation results to `outputs/phase4/`:

* **Convolution filters** — 3×3 kernels from early, middle and late convolution layers, plus
  per-layer weight statistics and per-filter L2-norm distributions (`filter_stats.csv`,
  `filters_*.png`, `filter_norms.png`);
* **Feature maps** — ReLU activations extracted with forward hooks at six layers from block 1 to
  block 4 (`feature_maps_*.png`, `feature_maps_comparison.png`, `feature_map_stats.csv`);
* **Grad-CAM** — gradient-weighted class-activation maps for the predicted class on 6 correctly
  classified and 6 misclassified Public Figures test images (`gradcam_examples.png`,
  `gradcam_grid.png`, `gradcam_metrics.csv`, `gradcam_summary.csv`);
* **Occlusion sensitivity** — a model-agnostic perturbation attribution on 6 of those test images
  (`occlusion_examples.png`, `occlusion_metrics.csv`, `occlusion_summary.csv`), which also serves
  as the second attribution method and lets us measure how well two independent explanation
  methods agree (`attribution_summary.csv`).

SHAP is not installed in the project environment, so **occlusion sensitivity** is used together
with Grad-CAM as the dependency-free, deterministic second explanation method (the assignment
allows Grad-CAM or SHAP; comparing Grad-CAM with a second, model-agnostic method strengthens the
analysis). The selected images, settings and summary are saved in `outputs/phase4/` (`run_info.json`,
`summary.txt`).

## Question A — Visualising filters and feature maps

### Convolution filters across depth

Five convolution layers are inspected, one or two per depth stage. For the first layer
(`features.0`, which receives the three RGB channels) every 3×3 filter is plotted directly as an
RGB patch. Deeper layers receive 32–128 input channels, so a single 3×3 kernel cannot be shown as
one RGB image; each kernel is averaged over its input channels and displayed as a diverging
heatmap (blue = negative mean weight, red = positive). `outputs/phase4/filter_stats.csv` stores
the full statistics (mean, standard deviation, minimum, maximum, fraction of near-zero weights and
per-filter L2 norms):

| Stage | Layer | Module | In → Out | Filters | Weight std | Fraction abs(w) < 0.01 | Mean filter L2 (min–max) |
|---|---|---|---:|---:|---:|---:|---:|
| Early | Block 1 · Conv1 (stride 2) | `features.0` | 3 → 32 | 32 | 0.1636 | 4.17 % | 0.842 (0.490–0.981) |
| Early | Block 1 · Conv2 | `features.3` | 32 → 32 | 32 | 0.1298 | 6.46 % | 2.200 (1.917–2.439) |
| Middle | Block 2 · Conv1 | `features.8` | 32 → 64 | 64 | 0.1341 | 6.98 % | 2.304 (1.467–2.839) |
| Middle | Block 3 · Conv2 | `features.19` | 128 → 128 | 128 | 0.1040 | 7.83 % | 3.641 (3.125–3.957) |
| Late | Block 4 · Conv1 | `features.24` | 128 → 256 | 256 | 0.0674 | 13.93 % | 2.289 (2.050–2.504) |

The first 32 filters of each selected layer are shown below (the late layer actually has 256
filters; 32 of them are displayed).

![Phase 4 — early filters, block 1 conv1 (RGB patches)](../outputs/phase4/filters_early_block1_conv1.png)

![Phase 4 — early filters, block 1 conv2 (mean over 32 input channels)](../outputs/phase4/filters_early_block1_conv2.png)

![Phase 4 — middle filters, block 2 conv1 (mean over 32 input channels)](../outputs/phase4/filters_middle_block2_conv1.png)

![Phase 4 — middle filters, block 3 conv2 (mean over 128 input channels)](../outputs/phase4/filters_middle_block3_conv2.png)

![Phase 4 — late filters, block 4 conv1 (mean over 128 input channels)](../outputs/phase4/filters_late_block4_conv1.png)

![Phase 4 — per-filter L2 norms across the five convolution layers](../outputs/phase4/filter_norms.png)

**What patterns the filters capture.** In the first-layer RGB patches (`features.0`) several
kernels are clearly **oriented gradients or edge detectors** (horizontal, vertical and diagonal
transitions between dark and bright rows/columns), others are **colour-opponent / centre-surround
blobs** (one colour in the centre and the opposite colour around it, or bright-vs-dark patches),
and a few respond to a corner-like or T-junction arrangement of colours. These are the classic
low-level face-recognition primitives needed to describe eye boundaries, eyebrows, lips, nostrils
and hair/background contours. In the deeper layers the channel-averaged 3×3 kernels still show
**structured signed patterns** (opposing positive and negative rows, columns, corners and
centre-surround shapes), but they look noisier and are much smaller in magnitude. This is expected
because a deep kernel acts on many abstract input channels whose signs can cancel when averaged:
the average over input channels is only a visual summary, and the effective operation depends on
which upstream channels are active for a given image. Quantitatively, the weight standard deviation
falls from 0.164 in the first layer to 0.067 in block 4 and the fraction of near-zero weights rises
from 4.2 % to 13.9 %, while L2 norms stay healthy (2.29 on average at block 4). Block 3 conv2 has
the largest mean filter norm (3.64) and the tightest spread (3.12–3.96), whereas block 2 conv1 has
the widest spread (1.47–2.84). None of the kernels has collapsed to zero, and even the late layer
keeps 86 % of its weights above 0.01 in magnitude.

### Feature maps across depth

Forward hooks capture ReLU activations at six layers, spanning early (`features.2`, `features.5`),
middle (`features.13`, `features.18`, `features.21`) and late (`features.26`) depth. Statistics
were averaged over the 12 selected test images (6 correctly classified + 6 misclassified; Section
B below):

| Stage | Layer | Module | Shape (C × H × W) | Positive frac. | Near-zero frac. | Mean activation | Mean max | Channel-mean std |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Early | Block 1 · Conv1 + ReLU | `features.2` | 32 × 112 × 112 | 0.419 | 0.644 | 0.264 | 12.92 | 0.272 |
| Early | Block 1 · Conv2 + ReLU | `features.5` | 32 × 112 × 112 | 0.335 | 0.713 | 0.195 | 8.53 | 0.088 |
| Middle | Block 2 · Conv2 + ReLU | `features.13` | 64 × 56 × 56 | 0.260 | 0.764 | 0.118 | 5.27 | 0.063 |
| Middle | Block 3 · Conv1 + ReLU | `features.18` | 128 × 28 × 28 | 0.173 | 0.848 | 0.046 | 3.66 | 0.028 |
| Middle | Block 3 · Conv2 + ReLU | `features.21` | 128 × 28 × 28 | 0.007 | 0.994 | 0.001 | 1.23 | 0.002 |
| Late | Block 4 · Conv1 + ReLU | `features.26` | 256 × 14 × 14 | 0.116 | 0.904 | 0.244 | 23.29 | 0.246 |

`feature_maps_early.png`, `feature_maps_middle.png` and `feature_maps_late.png` show the first 16
channels for one correctly classified test image (Kate Winslet, test index 2005, predicted with
probability 1.00); `feature_maps_comparison.png` shows how the channel-mean activation map of four
test images changes from early to middle to late layers.

![Phase 4 — early feature maps (block 1 conv1 + ReLU, 32 × 112 × 112, first 16 channels)](../outputs/phase4/feature_maps_early.png)

![Phase 4 — middle feature maps (block 3 conv1 + ReLU, 128 × 28 × 28, first 16 channels)](../outputs/phase4/feature_maps_middle.png)

![Phase 4 — late feature maps (block 4 conv1 + ReLU, 256 × 14 × 14, first 16 channels)](../outputs/phase4/feature_maps_late.png)

![Phase 4 — channel-mean activation maps for four test images across early / middle / late layers](../outputs/phase4/feature_maps_comparison.png)

**What the feature maps show.** Early feature maps are **dense, high-resolution and
edge/texture-like**: at 112 × 112 they preserve the face outline, eye sockets, eyebrows, nose,
lips, teeth, hair strands and earrings. Individual channels are selective to different structures
— some respond strongly to the eyes, some to the mouth/lips, some to vertical facial contours or
brightness gradients — while 64–71 % of their entries are near zero. At the middle stages the
spatial grid shrinks to 56 × 56 and then 28 × 28: the maps become **sparser and more semantic**,
highlighting the two eye regions and the mouth as coarse blobs, and the channel-mean maps in
`feature_maps_comparison.png` show the face layout rather than pixel-level texture. At the late
layer (14 × 14 × 256) only 11.6 % of activations are positive (90.4 % near zero); the channel-mean
map is a very coarse face template with the strongest responses around the eyes, upper face and
mouth. One notable observation is that `features.21` (block 3 conv2) is almost completely inactive
on these images (0.7 % positive, 99.4 % near zero, mean 0.001) — a near-dead ReLU stage after
BatchNorm — yet block 4 conv1 immediately recovers strong, sparse activations (max 23.29), so the
network still has a working path to the classifier; this is exactly the kind of insight that
inspecting feature maps provides.

**Early versus deep features and identity justifiability.** The hierarchy is clearly visible in
the numbers and pictures: early layers have **high spatial resolution and few channels**
(112 × 112 × 32) and capture generic, identity-agnostic facial structure shared by all 50 people;
middle layers trade resolution for channels (28 × 28 × 128) and combine those primitives into
coarse facial parts and configurations; the late layer is **spatially tiny and wide**
(14 × 14 × 256) and its channel-mean maps and channel selectivity (channel-mean std 0.246, by far
the highest) indicate identity-specific, class-relevant combinations. This mirrors the Phase 1
finding that face shape, eyes/eyebrows and mouth appearance are the discriminative cues for these
50 identities. The filters and feature maps therefore **justify using a CNN for identity
recognition**: the network builds a hierarchy from local edges/colour blobs to global face
structure, and (as shown with Grad-CAM below) its decision evidence sits on facial features rather
than the background. At the same time, no single filter or feature-map channel "is" a person:
identity evidence is distributed across many channels and is only assembled by global average
pooling and the linear classifier, which is consistent with the 93.20 % test accuracy and the
remaining lookalike confusions reported in Phase 3.

## Question B — Grad-CAM and occlusion sensitivity

### Selected test images and methods

The 12 test images are chosen deterministically (seed 429) from the saved Phase 3
`outputs/phase3/test_predictions.csv`: six correctly classified images from six distinct
identities (random class/image choice with the project seed) and the six **most confident
misclassifications** (highest predicted-class confidence among errors). The first three correct
and first three misclassified images are also used for occlusion sensitivity (6 images total).

| # | Test index | True label | Predicted label | Confidence | Role | Used for occlusion |
|---:|---:|---|---|---:|---|---|
| 1 | 2005 | Kate Winslet | Kate Winslet | 1.0000 | correct | yes |
| 2 | 83 | Clive Owen | Clive Owen | 0.9999 | correct | yes |
| 3 | 668 | David Duchovny | David Duchovny | 0.8868 | correct | yes |
| 4 | 924 | George Clooney | George Clooney | 1.0000 | correct | no |
| 5 | 961 | Gwyneth Paltrow | Gwyneth Paltrow | 0.9624 | correct | no |
| 6 | 1969 | Julia Roberts | Julia Roberts | 0.9861 | correct | no |
| 7 | 1050 | Halle Berry | Salma Hayek | 0.9975 | misclassified | yes |
| 8 | 1680 | Jessica Simpson | Katherine Heigl | 0.9973 | misclassified | yes |
| 9 | 2384 | Lindsay Lohan | Jennifer Aniston | 0.9965 | misclassified | yes |
| 10 | 3361 | Salma Hayek | Kate Winslet | 0.9858 | misclassified | no |
| 11 | 3225 | Renee Zellweger | Nicole Kidman | 0.9797 | misclassified | no |
| 12 | 3467 | Sharon Stone | Nicole Kidman | 0.9755 | misclassified | no |

**Grad-CAM** (Selvaraju et al., 2017) is computed for the **predicted class** at the last
convolution block ReLU (`features.26`, 14 × 14 × 256). For feature maps `A_k` and the gradient of
the predicted-class logit `y^c` with respect to them, the channel weights are
`α_k = (1 / Z) Σ_{i,j} ∂y^c / ∂A^k_{i,j}`, the map is
`L^c = ReLU(Σ_k α_k A_k)`, upsampled bilinearly to 224 × 224 and normalised to [0, 1]. High
values mark regions whose spatial features support the predicted identity. The model is in
evaluation mode and hooks/gradients are removed after every image.

**Occlusion sensitivity** slides a 32 × 32 grey patch (normalised value 0, i.e. mid-grey) over the
224 × 224 input with stride 32, giving a 7 × 7 grid (49 forward passes per image). For each patch
position the predicted-class probability is recomputed and the **probability drop**
`p_base − p_occluded` is recorded; positive cells mark regions that support the prediction. The
upsampled attribution map is compared with the Grad-CAM map (downsampled to the same 7 × 7 grid)
using the **Pearson correlation** and the **IoU of the top-25 % attribution masks**. The
**central-box mass** is the share of positive attribution inside the central 60 % × 60 % box
(columns 3–6 and rows 3–6 of a 7 × 7 grid, or the central 60 % of the 224 × 224 map); for a
spatially uniform attribution it equals `0.60 × 0.60 = 0.36`.

### Grad-CAM results

![Phase 4 — Grad-CAM triptych (input, Grad-CAM heatmap, overlay) for 2 correct and 2 misclassified test images](../outputs/phase4/gradcam_examples.png)

![Phase 4 — Grad-CAM overlays for all 12 selected test images (top: correct, bottom: misclassified)](../outputs/phase4/gradcam_grid.png)

| Test index | True → Predicted | Confidence | CAM peak (x, y) | Peak distance from centre | Central-box CAM mass (60 %) |
|---:|---|---:|---|---:|---:|
| 2005 | Kate Winslet → Kate Winslet | 1.0000 | (0.676, 0.319) | 0.253 | 0.583 |
| 83 | Clive Owen → Clive Owen | 0.9999 | (0.681, 0.248) | 0.310 | 0.412 |
| 668 | David Duchovny → David Duchovny | 0.8868 | (0.248, 0.181) | 0.407 | 0.317 |
| 924 | George Clooney → George Clooney | 1.0000 | (0.252, 0.252) | 0.350 | 0.508 |
| 961 | Gwyneth Paltrow → Gwyneth Paltrow | 0.9624 | (0.248, 0.324) | 0.308 | 0.473 |
| 1969 | Julia Roberts → Julia Roberts | 0.9861 | (0.252, 0.324) | 0.304 | 0.656 |
| 1050 | Halle Berry → Salma Hayek | 0.9975 | (0.752, 0.109) | 0.465 | 0.433 |
| 1680 | Jessica Simpson → Katherine Heigl | 0.9973 | (0.752, 0.252) | 0.354 | 0.634 |
| 2384 | Lindsay Lohan → Jennifer Aniston | 0.9965 | (0.819, 0.462) | 0.321 | 0.406 |
| 3361 | Salma Hayek → Kate Winslet | 0.9858 | (0.462, 0.752) | 0.255 | 0.624 |
| 3225 | Renee Zellweger → Nicole Kidman | 0.9797 | (0.748, 0.248) | 0.354 | 0.558 |
| 3467 | Sharon Stone → Nicole Kidman | 0.9755 | (0.319, 0.252) | 0.307 | 0.614 |

Group summary (`gradcam_summary.csv`; coordinates are normalised to [0, 1], centre = (0.5, 0.5)):

| Group | n | Mean confidence | Mean central-box CAM mass (chance 0.36) | Mean peak distance from centre |
|---|---:|---:|---:|---:|
| Correct | 6 | 0.9725 | 0.4915 | 0.3220 |
| Misclassified | 6 | 0.9887 | 0.5446 | 0.3426 |
| All | 12 | 0.9806 | 0.5181 | 0.3323 |

**Which regions the model uses.** Across all 12 images, **51.8 %** of the Grad-CAM mass lies in
the central 60 % × 60 % box, well above the 36 % expected for a uniform (spatially uninformative)
map, and the mean CAM peak is only 0.332 (normalised units) from the image centre. Visually, the
hot spots are concentrated on the **eyes and eyebrows** (often both eyes), with secondary
activation on the **mouth/lips and chin**, and little evidence on background corners or image
borders. For example, Kate Winslet's map highlights both eyes and the mouth; Clive Owen's map
highlights both eyes almost exclusively; Julia Roberts' map highlights the eyes and lips (and has
the highest central mass, 0.656). Gwyneth Paltrow's and Sharon Stone's maps focus strongly on one
eye/eyebrow area with a weaker response on the other eye. This is consistent with a face
recogniser that reads identity from the eye/brow region and mouth shape — the same cues a person
would use — rather than from image artefacts.

**Correct versus misclassified images.** The six misclassifications are the model's *most
confident* errors (mean confidence 0.9887 vs 0.9725 for correct images), so they are deliberately
hard cases. Their Grad-CAM maps still sit on the face (central mass 0.5446, even slightly higher
than 0.4915 for correct images; mean peak distance 0.343 vs 0.322) and mostly highlight eyes and
eyebrows (e.g. Jessica Simpson → Katherine Heigl on both eyes, Halle Berry → Salma Hayek on the
eyes and brow). Thus the errors are **not** caused by the model looking at the background or at
spurious corners; the network looks at the right facial regions but maps the facial appearance to
the wrong identity — exactly the lookalike confusions observed in Phase 3 (Lindsay Lohan →
Jennifer Aniston; Renee Zellweger and Sharon Stone → Nicole Kidman; Salma Hayek → Kate Winslet).
Two of the misclassified maps (Salma Hayek → Kate Winslet, peak at (0.462, 0.752), and Lindsay
Lohan → Jennifer Aniston, peak at (0.819, 0.462)) put their strongest activation on the mouth or
on the visible eye beside the hair fringe, showing that a wrong identity can be driven by a subset
of facial features rather than by the whole face.

### Occlusion sensitivity results and agreement with Grad-CAM

![Phase 4 — occlusion sensitivity triptych (input, predicted-class probability drop, overlay) for 3 correct and 3 misclassified test images](../outputs/phase4/occlusion_examples.png)

| Test index | True → Predicted | Confidence / base prob. | Max probability drop | Mean positive drop | Fraction of positive cells | Central-box positive-drop share (60 %) | Pearson r vs Grad-CAM | Top-25 % mask IoU |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2005 | Kate Winslet → Kate Winslet | 1.0000 | 0.0013 | 0.0000 | 0.612 | 0.574 | 0.446 | 0.500 |
| 83 | Clive Owen → Clive Owen | 0.9999 | 0.0256 | 0.0009 | 0.673 | 0.590 | 0.548 | 0.733 |
| 668 | David Duchovny → David Duchovny | 0.8868 | 0.7259 | 0.0771 | 0.612 | 0.277 | 0.687 | 0.529 |
| 1050 | Halle Berry → Salma Hayek | 0.9975 | 0.0840 | 0.0066 | 0.694 | 0.445 | 0.156 | 0.368 |
| 1680 | Jessica Simpson → Katherine Heigl | 0.9973 | 0.0823 | 0.0044 | 0.653 | 0.394 | 0.575 | 0.368 |
| 2384 | Lindsay Lohan → Jennifer Aniston | 0.9965 | 0.0316 | 0.0028 | 0.796 | 0.440 | 0.836 | 0.444 |

Group summary (`occlusion_summary.csv`):

| Group | n | Mean confidence | Mean max probability drop | Mean positive drop | Central-box positive-drop share (chance 0.36) | Pearson r vs Grad-CAM | Top-25 % mask IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correct | 3 | 0.9622 | 0.2510 | 0.0260 | 0.4803 | 0.5601 | 0.5876 |
| Misclassified | 3 | 0.9971 | 0.0660 | 0.0046 | 0.4259 | 0.5225 | 0.3938 |
| All | 6 | 0.9797 | 0.1585 | 0.0153 | 0.4531 | 0.5413 | 0.4907 |

**What occlusion shows.** Positive-drop attribution is again concentrated in the central face:
**45.3 %** of the positive drop lies in the central 60 % × 60 % box (chance 0.36), and 67.4 % of
the 49 patch positions have a positive drop on average, meaning hiding most individual patches
slightly reduces the predicted-class probability. The clearest localisation is for **David
Duchovny** (confidence 0.8868, the least saturated sample): occluding the top-left
forehead/hairline patch drops the predicted-class probability by **0.726**, the largest single
effect in the study, and the map is dominated by that patch (central share only 0.277). For the
very confident samples (confidence ≥ 0.9965) the maximum probability drop is small (0.0013–0.0840)
even when the identity of the peak region matches Grad-CAM, because the softmax probability is
already saturated near 1.0 and has little room to fall; the `occlusion_examples.png` rows for
Kate Winslet and Clive Owen therefore look almost black even though the relative 7 × 7 pattern
still has structure. The occlusion map should be read as a **coarse, probability-scale**
sensitivity measure (7 × 7 blocks of 32 × 32 pixels), not as a pixel-accurate segmentation.

**Agreement between Grad-CAM and occlusion.** The two explanation methods agree moderately:
across the 6 images the mean Pearson correlation between the Grad-CAM and occlusion grids is
**0.541** (correct 0.560, misclassified 0.523) and the mean top-25 % attribution-mask IoU is
**0.491** (correct 0.588, misclassified 0.394). Agreement is strongest where probabilities are
not saturated and the attribution is spatially structured — Lindsay Lohan → Jennifer Aniston
(r = 0.836), David Duchovny (r = 0.687) and Clive Owen (IoU = 0.733) — and weakest for Halle Berry
→ Salma Hayek (r = 0.156). Because both methods highlight the eye/face region more than chance
while differing in the fine pattern, the safest conclusion is that **both converge on the central
face as the main evidence region, with Grad-CAM giving smoother, more eye-focused maps and
occlusion giving coarser, occasionally corner-dominated or saturation-limited maps**.

### What the interpretation shows and its limitations

* **Identity evidence is facial and hierarchical.** Filters progress from colour/edge primitives
  to abstract signed patterns; feature maps progress from detailed, dense face contours to sparse,
  coarse face-layout representations; Grad-CAM and occlusion both place most attribution on the
  eyes/eyebrows and mouth in the central face. This supports that the 93.20 % test accuracy comes
  from facial structure, not background shortcuts.
* **Misclassifications are face-driven, not background-driven.** The most confident errors have
  central-face attribution comparable to (even slightly higher than) correct images; they appear
  to be genuine lookalike confusions among identities with similar appearance, consistent with
  the Phase 3 confusion analysis.
* **Limitations.** The attribution study covers 12 images for Grad-CAM and 6 for occlusion from a
  single model and single training seed; the misclassified set is the most confident errors (so
  it is not representative of the full error distribution). Grad-CAM is computed on a 14 × 14
  grid (each cell spans about 16 × 16 input pixels), occlusion uses a coarse 7 × 7 grid and a grey
  baseline, and near-saturated probabilities compress occlusion drops. SHAP was not available in
  the environment; occlusion sensitivity was used instead. Finally, deeper filters are visualised
  by averaging over input channels, which is only a qualitative summary of their true multi-channel
  operation.

The per-image values and reproducibility settings for all figures in this section are stored in
`outputs/phase4/` (`selected_test_images.csv`, `filter_stats.csv`, `feature_map_stats.csv`,
`gradcam_metrics.csv`, `gradcam_summary.csv`, `occlusion_metrics.csv`, `occlusion_summary.csv`,
`attribution_summary.csv`, `run_info.json`, `summary.txt`).
---

# Phase 5 — Transfer Learning & Face Detection (30 points)

This phase transfers the **best saved Phase 3 model** (`ImprovedCNN`, experiment
`E6_no_augmentation`, 596,434 trainable parameters, 50 Public Figures classes, dropout 0.3, best
epoch 60, validation accuracy 98.66 %, test accuracy 93.20 %) to the **11-class Celebrity Faces**
dataset and studies whether MTCNN face detection preprocessing helps. `src.phase5.run_phase5`:

* loads `outputs/phase3/best_model.pt` as the **source model**;
* **replaces the final 50-class classifier** with a new **11-class head**
  (`Dropout(0.3) → Linear(256, 11)`, 2,827 trainable parameters) and **freezes every earlier
  layer** (583,584 parameters), so only the new head is trained — a standard linear-probe
  transfer-learning setup;
* evaluates the transfer model on the **original** Celebrity Faces test split (840 / 180 / 180
  train/validation/test, split seed 429) with the same metrics and figures as Phases 2–4;
* runs **MTCNN face detection** (`facenet-pytorch`, `MTCNN(keep_all=True, thresholds=[0.6, 0.7, 0.7])`)
  on every image, crops the main face with a 25 % margin, and saves the processed dataset with the
  **same class folders and file names**, so **re-evaluation reuses the identical split**;
* compares the original and processed test results and discusses whether face detection — here and
  if applied before Phase 1/2 — helps identity recognition.

The classifier head is trained for at most 150 epochs (Adam, lr 1e-3, weight decay 1e-5, batch 32)
with early stopping on validation accuracy; it selected **epoch 146** (validation loss 2.0566,
validation accuracy 36.67 %). All results are in `outputs/phase5/`.

## Question A — preparing the model for transfer learning

The source backbone is copied into a fresh `ImprovedCNN` and its parameters are frozen
(`requires_grad = False`); only the new `Dropout(0.3) → Linear(256, 11)` classifier is optimised.
Because the backbone never changes, its 256-d global-average-pooling features are extracted **once**
for the train and validation splits and the head is trained on those cached features, which makes
the head training fast and exactly equivalent to a frozen-backbone forward pass (the full transfer
model — frozen backbone + trained head — is reconstructed for evaluation).

| Component | Layers | Trainable parameters |
|---|---|---:|
| Frozen backbone (`features` + `gap`) | all convolution / BatchNorm / pooling | 583,584 (frozen) |
| New classifier head (`classifier`) | `Dropout(0.3)`, `Linear(256 → 11)` | 2,827 |
| **Full transfer model** | — | **586,411 total, 2,827 trainable** |

## Question B — evaluation on the original Celebrity Faces test set

![Phase 5 — classifier-head training curves (frozen backbone)](../outputs/phase5/transfer_head/training_curves.png)

| Metric (original test set) | Value |
|---|---:|
| Test loss | 1.9655 |
| Accuracy | 34.44 % |
| Precision (macro) | 0.3597 |
| Recall (macro) | 0.3061 |
| F1-score (macro) | 0.2961 |
| AUC (macro, one-vs-rest) | 0.7658 |
| Top-5 accuracy | 76.67 % |

Per-class, **Denzel Washington** (F1 0.514) and **Robert Downey Jr** (F1 0.606) transfer best,
while **Johnny Depp** and **Sandra Bullock** are never recovered (F1 0.000). The confusion
structure is dominated by the largest class: most errors are sent to **Scarlett Johansson**
(30 test images, recall 0.767, precision 0.319), e.g. 9 Sandra Bullock, 8 Jennifer Lawrence,
7 Johnny Depp and 6 Tom Hanks test images predicted as Scarlett Johansson.

![Phase 5 — original test set, row-normalised confusion matrix](../outputs/phase5/original/confusion_matrix.png)

![Phase 5 — original test set, one-vs-rest ROC curves](../outputs/phase5/original/roc_curves.png)

![Phase 5 — original test set, sample predictions](../outputs/phase5/original/sample_predictions.png)

For the misclassified original test images, `outputs/phase5/original/misclassified_reference.png`
pairs each true test image with an example image of the predicted celebrity (the notebook
rebuilds it from `test_predictions.csv` when loading a snapshot that lacks it).

## Question C — MTCNN face detection and cropping

MTCNN located a face in **1,199 of 1,200 images (99.92 %)**. The single miss is one **Tom Hanks**
image (0.99 detection rate for that class); it falls back to the resized original so the processed
dataset keeps exactly 1,200 images and the identical split. **113 images contained more than one
detected face** (mean 1.14 faces/image); in those cases the **largest** box is kept (ties broken by
detector probability). The mean selected detection probability is 0.999.

| Class | Images | Detected | No face | Detection rate | Mean faces | Multi-face |
|---|---:|---:|---:|---:|---:|---:|
| Angelina Jolie | 100 | 100 | 0 | 1.00 | 1.14 | 10 |
| Brad Pitt | 100 | 100 | 0 | 1.00 | 1.17 | 11 |
| Denzel Washington | 100 | 100 | 0 | 1.00 | 1.06 | 4 |
| Jennifer Lawrence | 100 | 100 | 0 | 1.00 | 1.18 | 11 |
| Johnny Depp | 100 | 100 | 0 | 1.00 | 1.17 | 13 |
| Megan Fox | 100 | 100 | 0 | 1.00 | 1.00 | 0 |
| Natalie Portman | 100 | 100 | 0 | 1.00 | 1.09 | 7 |
| Robert Downey Jr | 100 | 100 | 0 | 1.00 | 1.34 | 17 |
| Sandra Bullock | 100 | 100 | 0 | 1.00 | 1.24 | 15 |
| Scarlett Johansson | 200 | 200 | 0 | 1.00 | 1.14 | 22 |
| Tom Hanks | 100 | 99 | 1 | 0.99 | 1.03 | 3 |
| **Total** | **1200** | **1199** | **1** | **0.999** | **1.14** | **113** |

![Phase 5 — MTCNN detection and cropping examples (green = detected box)](../outputs/phase5/face_detection_grid.png)

## Question D — evaluation on the MTCNN-processed test set (identical split)

The **same** transfer model (frozen backbone + trained head) is re-run on the MTCNN-cropped test
images, which keep the original class folders and file names, so the test set is identical by
construction.

| Metric (MTCNN test set) | Value |
|---|---:|
| Test loss | 2.0044 |
| Accuracy | 31.11 % |
| Precision (macro) | 0.3376 |
| Recall (macro) | 0.3000 |
| F1-score (macro) | 0.2836 |
| AUC (macro, one-vs-rest) | 0.7946 |
| Top-5 accuracy | 77.22 % |

![Phase 5 — MTCNN test set, row-normalised confusion matrix](../outputs/phase5/processed/confusion_matrix.png)

![Phase 5 — MTCNN test set, one-vs-rest ROC curves](../outputs/phase5/processed/roc_curves.png)

![Phase 5 — MTCNN test set, sample predictions](../outputs/phase5/processed/sample_predictions.png)

For the misclassified MTCNN-processed test images,
`outputs/phase5/processed/misclassified_reference.png` pairs each true test image with an example
image of the predicted celebrity (rebuilt from `test_predictions.csv` when needed).

## Question E — original vs processed comparison and discussion

![Phase 5 — original vs MTCNN-processed test metrics](../outputs/phase5/comparison.png)

| Test set | Loss | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | AUC (macro) | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Celebrity Faces | 1.9655 | 34.44 % | 0.3597 | 0.3061 | 0.2961 | 0.7658 | 76.67 % |
| MTCNN-processed Celebrity Faces | 2.0044 | 31.11 % | 0.3376 | 0.3000 | 0.2836 | 0.7946 | 77.22 % |
| **Δ (processed − original)** | +0.0389 | **−3.33 pp** | −0.0221 | −0.0061 | −0.0125 | +0.0288 | +0.56 pp |

* **The frozen backbone transfers only weakly.** Training just the new head reaches **34.44 %**
  accuracy (macro-F1 0.296, macro-AUC 0.766, top-5 76.67 %) against a **9.1 %** chance level. The
  source `ImprovedCNN` was trained *from scratch* on the 50 Public Figures identities, so its 256-d
  GAP features encode *those* people rather than generic face structure; the eleven Celebrity Faces
  identities are unseen and come from a different image style. This is a property of the features,
  not a training artefact: the macro-AUC (0.77) is far above chance and the linear probe saturates
  near this level, but most confusions collapse onto the dominant **Scarlett Johansson** class. The
  training curve shows the head still improving slowly at the patience limit, so a small
  fraction of the gap is optimisation, but the ceiling itself is low.
* **MTCNN face detection slightly hurt accuracy here (34.44 % → 31.11 %, −3.33 pp).** Detection was
  almost perfect (99.92 %) and the difference is well within the ±2–3 pp noise of a 180-image test
  set; note the processed set still has a marginally **higher** macro-AUC (0.795 vs 0.766) and top-5
  accuracy (77.22 % vs 76.67 %). The most consistent explanation is that the **frozen features were
  learned on full frames with background and hair**, and tightly cropping to the face removes
  context the probe relied on and changes the object scale; with only 840 target training images and
  the backbone frozen, the head cannot re-adapt to the new framing. Detection therefore did not
  translate into a classification gain in this configuration.
* **Applying face detection earlier (before Phase 1/2) would most likely have helped.** If the
  *source* model had itself been trained on centred, MTCNN-aligned face crops of Public Figures,
  its backbone would learn identity features from faces rather than from full scenes, and the
  train/test domains of this phase would match — removing exactly the mismatch that makes the crop
  preprocessing neutral/negative here. Combined with **unfreezing the last convolutional block** to
  fine-tune a few layers on Celebrity Faces (rather than training only a linear head), that is the
  natural next step we would take with more compute; the pipeline in `src/phase5.py` already exposes
  the frozen-feature extraction and model-rebuild helpers needed for it.

---

# Reproducibility

* **Repository:** <https://github.com/AHK-0214/CI_CNN>
* **Notebook:** `notebooks/project_colab.ipynb` clones/pulls the repo, installs
  `requirements.txt`, unzips the lowercase `data.zip` (expected in
  `MyDrive/Colab Notebooks/CI_CNN/data.zip` for Google Drive mode, or uploaded interactively in
  upload mode), runs the Phases 1–5 pipeline in sections, displays the tables/figures, and saves
  outputs. It has one snapshot/retrain switch: with `RERUN_TRAINING = False` (the default) it
  restores the saved snapshot (`phase_outputs.zip` on Drive, or local `outputs/phase1`,
  `outputs/phase2`, `outputs/phase3` / `outputs/phase3_extended`, `outputs/phase4`, `outputs/phase5`)
  and loads all results from disk via `src/artifacts.py` without training; any phase whose saved
  outputs are missing from the snapshot is run automatically (Phase 2/3 train, Phase 4 interprets
  the restored Phase 3 model, Phase 5 trains the new head and runs MTCNN) instead of failing; a
  legacy Phase 2 snapshot trained under the older 15-epoch policy is detected and retrained
  under the unified max-100 early-stopping policy; with
  `RERUN_TRAINING = True`
  it runs/resumes the training pipeline, and `RESUME_FROM_CHECKPOINTS = False` retrains from scratch.
  Phase 3 writes to `outputs/phase3/` (or `outputs/phase3_extended/` with `--extended` / on Drive),
  and the final snapshot contains all six experiments E1–E6. Phase 4 loads the saved Phase 3 best
  checkpoint and writes to `outputs/phase4/` in both modes; it never retrains. Phase 5 loads the same
  Phase 3 checkpoint, trains only a new 11-class classifier head and runs MTCNN face detection,
  writing to `outputs/phase5/`.
* **Command line:** `python -m src.phase1`, `python -m src.phase2` (requires PyTorch, intended for
  a GPU runtime; unified max-100-epoch + early-stopping policy identical to Phase 3; resumes
  from `outputs/phase2/last_checkpoint.pt` when settings match, `--no-resume` starts from
  scratch, `--no-early-stopping` disables early stopping), `python -m src.phase3` (six configurations with unified early stopping;
  `--epochs` overrides max epochs, `--no-early-stopping` disables early stopping, `--no-resume`
  retrains all experiments, `--extended` writes `outputs/phase3_extended`). Each Phase 3 experiment
  resumes from its own checkpoint when settings match; after every epoch a checkpoint is saved and
  after every finished experiment its best checkpoint is evaluated on test and
  `experiments_summary.csv`, `experiments_summary.png` and `progress.md` are updated.
  `python -m src.phase4` runs Phase 4 interpretation from the saved `outputs/phase3/best_model.pt`
  (or `--phase3-dir <dir>`) without retraining and writes `outputs/phase4/`; options include
  `--output-dir`, `--device`, `--correct`, `--wrong`, `--occlusion-samples` and `--no-save`.
  `python -m src.phase5` runs Phase 5 (transfer learning + MTCNN face detection) from the saved
  `outputs/phase3/best_model.pt` (or `--phase3-dir <dir>`) and writes `outputs/phase5/`; options
  include `--output-dir`, `--processed-dir`, `--device`, `--epochs`, `--skip-detection`,
  `--force-detection`, `--no-resume` and `--no-save`.
* **Seed:** `SEED = 429` in `src/config.py` is used for every split, model initialisation and
  training run; Phase 4 also uses it to select the interpreted test images deterministically from
  the saved Phase 3 predictions, and Phase 5 uses it for the Celebrity Faces split, the classifier-
  head training and the face-detection figure sampling. All Phase 2 and Phase 3 models are trained
  from scratch with no pretrained weights, and both use the same Public Figures 14,000 / 3,500 /
  4,000 train/validation/test split. Phase 4 does not train any model; Grad-CAM and occlusion
  sensitivity are deterministic forward/backward evaluations of the saved Phase 3 model. Phase 5
  trains only a new 11-class classifier head on frozen features of the saved Phase 3 model.
* **Outputs:** `outputs/phase1/` — count tables, split summaries, split index CSVs, count chart and
  sample-image grids. `outputs/phase2/` — `architecture.txt`, `training_history.csv`,
  `training_curves.png`, `metrics.csv`, `per_class_metrics.csv`, `top_confusions.csv`,
  `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion_matrix.png`,
  `roc_curves.png`, `sample_predictions.png`, `misclassified.png`, `misclassified_reference.png`,
  `test_predictions.csv`, `run_info.json`, `best_model.pt`, `last_checkpoint.pt`. `outputs/phase3/` — `experiments/<name>/`
  (per-experiment checkpoints, histories, curves, architecture, metrics, confusion matrix, ROC,
  predictions and `experiment_info.json`), `experiments_summary.csv` and `.png`, `progress.md`,
  `best_experiment.json`, `best_model.pt`, `architecture.txt`, `training_history.csv`,
  `training_curves.png`, `metrics.csv`, `per_class_metrics.csv`, `top_confusions.csv`,
  `confusion_matrix.csv` (+ normalized), `confusion_matrix.png`, `roc_curves.png`,
  `sample_predictions.png`, `misclassified.png`, `misclassified_reference.png`,
  `test_predictions.csv`, `comparison_with_phase2.csv`, `run_info.json`. `outputs/phase4/` — `filter_stats.csv`, `filters_<stage>_<layer>.png` (five
  filter-grid figures), `filter_norms.png`, `feature_map_stats.csv`, `feature_maps_{early,middle,late}.png`,
  `feature_maps_comparison.png`, `selected_test_images.csv`, `gradcam_examples.png`, `gradcam_grid.png`,
  `gradcam_metrics.csv`, `gradcam_summary.csv`, `occlusion_examples.png`, `occlusion_metrics.csv`,
  `occlusion_summary.csv`, `attribution_summary.csv`, `run_info.json`, `summary.txt`.
  `outputs/phase5/` — `face_detection.csv`, `face_detection_summary.csv`, `face_detection_grid.png`,
  `transfer_head/` (`training_history.csv`, `training_curves.png`, `best_model.pt`,
  `last_checkpoint.pt`), `transfer_model.pt`, `architecture.txt`, `original/` and `processed/`
  (each with `metrics.csv`, `per_class_metrics.csv`, `top_confusions.csv`, `confusion_matrix.csv`
  (+ normalized), `confusion_matrix.png`, `roc_curves.png`, `sample_predictions.png`,
  `misclassified.png`, `misclassified_reference.png`, `test_predictions.csv`),
  `comparison_original_vs_processed.csv`,
  `comparison.png`, `run_info.json`, `summary.txt`.
* **Data:** `data/Public Figures` (50 classes, `<person>/{train,test}`) and `data/Celebrity Faces`
  (11 classes, used in Phase 5); the MTCNN-processed copy is written to
  `data/Celebrity Faces MTCNN/` with the same class/folder structure. The data archive and extracted
  `data/` folder are local/Colab artifacts and are not stored in git. `outputs/` is also not
  committed to git (the saved snapshot is kept separately in `phase_outputs.zip` / the Drive
  snapshot folder).
* **AI-assistance note:** AI coding-assistant tools were used to help draft/debug code and organise
  the report text. All experiments, tables, numbers and figures were produced by the project code
  from the stated data and seed; the team is responsible for checking the correctness of the code,
  analyses and results.
