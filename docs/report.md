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
`RERUN_TRAINING = True` the notebook resumes or re-runs the training modules. The notebook also
contains optional **bonus** sections (partial fine-tuning of the Phase 5 transfer model, produced by
`src/finetune.py`, and the "Celebrity Twin" demo, produced by `src/celebrity_twin.py`); they are
documented after the Phase 5 part of this report. Re-running the
notebook regenerates every number and figure used here. The project repository is <https://github.com/AHK-0214/CI_CNN>.

---

# Phase 1 — Dataset exploration & preparation (2 points)

Two independent datasets are used in this project:

* **Public Figures** — 50 identities in `<person>/{train, test}/` folders; used for Phases 2–4.
* **Celebrity Faces** — 11 different celebrities in `<celebrity>/` folders with no predefined split;
  used later for Phase 5 (transfer learning / face detection).

## Question A — Dataset structure and visual differences / similarities between classes

### Public Figures dataset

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

### Celebrity Faces dataset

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

## Question B — Splitting method and number of images per set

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

> **Unified training policy (fair comparison).** Phase 2 uses the **same training policy as
> Phase 3**: up to **100 epochs** (`config.PHASE2_MAX_EPOCHS = 100`) with early stopping on
> `val_acc` (`min_delta = 0.003`, `patience = 8`, restore the best validation checkpoint).
> The saved snapshot is the final run under this policy: it resumed from the earlier 15-epoch
> checkpoint, trained epochs 16–17, and early-stopped at **epoch 17**. The best validation
> checkpoint remains **epoch 12**, so its validation and test metrics are unchanged, but the
> saved history/curves and metadata (`stopped_early = true`, `stopped_epoch = 17`) now reflect
> the unified policy.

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
| Epochs | maximum 100 (`config.PHASE2_MAX_EPOCHS = 100`); early-stopped at epoch 17 (best checkpoint epoch 12) |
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

The saved training history (17 epochs in `outputs/phase2/training_history.csv`; 15 epochs
from the first run plus 2 resumed epochs under the unified policy) is summarised below.

| Quantity | Value |
|---|---:|
| Best epoch (`run_info.json → best_epoch`) | 12 |
| Best validation accuracy (`best_val_acc`) | **97.66 %** (0.9766) |
| Best validation loss (`best_val_loss`) | **0.1685** |
| Training accuracy at the best epoch | 97.74 % (0.9774) |
| Training loss at the best epoch | 0.0794 |
| Final epoch (17) validation accuracy / loss | 92.89 % / 0.3667 |
| Final epoch (17) training accuracy / loss | 98.51 % / 0.0456 |
| Early stopping | yes, at epoch 17 (`stopped_early = true`, `stopped_epoch = 17`) |
| Total training time (`total_training_time_sec`, on a T4 GPU) | 1,239.60 s ≈ 20.7 min (1,080.53 s for epochs 1–15 + 159.07 s for epochs 16–17) |

### Analysis — train/validation/test behaviour and overfitting

* **Train vs validation behaviour.** At the best epoch (12), training accuracy was **97.74 %**
  (train loss **0.0794**) while validation accuracy was **97.66 %** (validation loss **0.1685**) —
  a train–validation accuracy gap of only **+0.09 pp** at that point. The resumed epochs (16–17)
  confirmed the instability: training accuracy climbed to **98.51 %** and train loss fell to
  **0.0456** at epoch 17, while validation accuracy dropped to **92.89 %** and validation loss
  rose to **0.3667** (a final train–validation gap of **+5.63 pp**). Validation loss was lowest at
  epoch 12 and then increased, with large epoch-to-epoch spikes (e.g. 0.458 at epoch 10, 0.500 at
  epoch 13, 0.367 at epoch 17), even though training loss kept decreasing. This divergence —
  falling train loss while validation loss rises and becomes unstable — is the expected sign of
  **overfitting** in the deliberately unregularised baseline.
* **Signs of overfitting.** The baseline has no data augmentation, dropout, BatchNorm or weight
  decay by design. Training accuracy continues climbing toward 98.5 % and training loss keeps
  falling, while validation loss stops improving at epoch 12 and the train–validation gap widens
  from **+0.09 pp** at epoch 12 to **+5.63 pp** at epoch 17. Validation loss is also much noisier
  than training loss (spikes at epochs 10, 13 and 17), showing that the unnormalised network's
  confidence on unseen images is fragile. The unified early-stopping rule stopped training at
  epoch 17 and restored the epoch-12 checkpoint.
* **Validation vs test behaviour.** The best-validation checkpoint (epoch 12) reached **84.70 %**
  test accuracy (test loss **1.2223**), compared with **97.66 %** best validation accuracy
  (validation loss 0.1685). This is a **12.96 pp** validation-to-test drop and roughly a 7.3× higher
  loss on test. Sampling noise on 3,500/4,000 images is only around ±0.5–0.6 pp, so this gap is far
  larger than chance. It reflects a combination of (i) validation-selection optimism — the best
  epoch is the maximum over 17 evaluations on the same validation set — (ii) the test split being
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
started rising after epoch 12, validation accuracy fell to 92.89 % by epoch 17, and its
best-validation checkpoint reached only 84.70 % test accuracy (with 1.2223 test loss) despite
97.66 % validation accuracy. Phase 3 improves the model with **BatchNorm**, **Dropout**,
**training-only data augmentation**, **weight decay** and training under the **same unified
max-100-epoch + early-stopping policy as Phase 2**, then performs a **mandatory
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
   `dropout = 0.0` (experiment E2, the validation-selected winner) removes all dropout layers.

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
* **Longer training with best-checkpoint restoration / early stopping** under the **same unified
  max-100-epoch / early-stopping policy as Phase 2** (see the policy subsection below).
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
`E2_no_dropout`**: maximum **100 epochs** (`config.PHASE3_MAX_EPOCHS = 100` for Phase 3 and
`config.PHASE2_MAX_EPOCHS = 100` for Phase 2), monitor **`val_acc`**, stop when `val_acc` has not
improved by at least **`min_delta = 0.003`** (0.3 percentage points) for **`patience = 8`**
consecutive epochs relative to the last qualifying improvement, and restore the best validation
checkpoint. Phase 2 uses the exact same dictionary
(`config.PHASE2_EARLY_STOPPING = dict(config.PHASE3_EARLY_STOPPING)`), so the baseline vs
improved comparison is trained under identical rules.

**Final snapshot trained under this policy.** The saved Phase 3 snapshot is the completed run
under the unified policy: every experiment stopped early before the 100-epoch maximum at
**E1 87 / E2 31 / E3 93 / E4 93 / E5 58 / E6 51 epochs** (all six marked `stopped_early = true`,
with `run_info.json` recording `early_stopping = {monitor: val_acc, min_delta: 0.003,
patience: 8}`). No fixed per-experiment budgets from earlier snapshots remain. The Phase 2
snapshot was likewise resumed/finished under this policy and early-stopped at epoch 17 (its best
checkpoint remains epoch 12). This makes the Phase 2 vs Phase 3 and E1–E6 comparisons genuinely
same-policy comparisons.

## Question B — Training and validation results

### Six-experiment comparison table (validation results and settings)

Every experiment was trained on the 14,000-image train split and evaluated on the 3,500-image
validation split. The table reports the required settings (optimizer, learning rate, batch size,
dropout rate, methods used) and the **best validation accuracy** (selection criterion), together
with the best epoch, saved epoch count, validation loss and test accuracy/loss for completeness.

| Exp | Optimizer | LR | Batch | Dropout | Methods (all ImprovedCNN) | Saved epochs (best) | Best val acc | Best val loss | Test acc | Test loss |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **E1** `E1_bn_drop0.3_aug_adam_1e-3` | Adam | 1e-3 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 87 (86) | 97.20 % | 0.1213 | **94.62 %** | **0.2254** |
| **E2** `E2_no_dropout` | Adam | 1e-3 | 32 | 0.0 | BatchNorm, Augmentation, Weight decay 1e-4 | 31 (23) | **99.23 %** | **0.0430** | 94.17 % | 0.2296 |
| **E3** `E3_adam_lr3e-4` | Adam | 3e-4 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 93 (92) | 96.34 % | 0.1555 | 92.85 % | 0.2697 |
| **E4** `E4_sgd_lr1e-2` | SGD (mom 0.9) | 1e-2 | 32 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 93 (90) | 96.14 % | 0.1525 | 93.10 % | 0.2651 |
| **E5** `E5_batch64` | Adam | 1e-3 | 64 | 0.3 | BatchNorm, Dropout 0.3, Augmentation, Weight decay 1e-4 | 58 (56) | 95.20 % | 0.1945 | 92.25 % | 0.2974 |
| **E6** `E6_no_augmentation` | Adam | 1e-3 | 32 | 0.3 | BatchNorm, Dropout 0.3, Weight decay 1e-4 | 51 (43) | 97.43 % | 0.1414 | 91.22 % | 0.3577 |

Supporting training statistics (train accuracy at the best epoch, train–validation gap, and time):

| Exp | Train acc at best | Best-epoch train–val gap | Final-epoch train–val gap (`train_val_gap`) | Training time |
|---|---:|---:|---:|---:|
| **E1** | 85.56 % | −11.64 pp | −10.91 pp | 9,073.15 s ≈ 2.52 h |
| **E2** | 98.81 % | −0.41 pp | **+0.89 pp** | 2,970.70 s ≈ 0.83 h |
| **E3** | 85.03 % | −11.31 pp | −10.77 pp | 8,930.85 s ≈ 2.48 h |
| **E4** | 83.69 % | −12.46 pp | −11.83 pp | 8,767.33 s ≈ 2.44 h |
| **E5** | 82.67 % | −12.53 pp | −11.80 pp | 5,441.71 s ≈ 1.51 h |
| **E6** | 86.14 % | −11.29 pp | −8.94 pp | 3,459.89 s ≈ 0.96 h |

**Selection by validation accuracy:** `E2_no_dropout` has the best validation accuracy
(**99.23 %**) and best validation loss (**0.0430**), so it is the Phase 3 winner and its best
checkpoint (epoch 23) is evaluated on the test set (Question C). By the protocol, model selection
uses validation only. It is worth noting that `E1` has the highest test accuracy (**94.62 %**) and
lowest test loss (**0.2254**) in the grid; the difference between E1 and E2 on test is only
0.45 pp (≈ 18 of 4,000 images) with one seed, so the validation–test disagreement is within noise
and both models strongly beat the baseline. At the other extreme, `E6_no_augmentation` reaches
97.43 % validation accuracy (second highest) but the **lowest** test accuracy (91.22 %) and
highest test loss (0.3577), a 6.21 pp validation–test gap.

![Phase 3 — best validation accuracy of the six tuning experiments](../outputs/phase3/experiments_summary.png)

### Learning curves of the winning model

The best experiment (E2) training/validation loss and accuracy curves are shown below
(`outputs/phase3/training_curves.png`; each individual experiment's curves are saved under
`outputs/phase3/experiments/<name>/training_curves.png`):

![Phase 3 final model (E2_no_dropout) — training and validation curves](../outputs/phase3/training_curves.png)

The training set was evaluated in `model.train()` mode with **training augmentation active**
(E2 has no dropout layers), while validation was evaluated in `model.eval()` mode on clean images;
this explains the slightly negative best-epoch train–validation gap (−0.41 pp). Both train and
validation loss improve sharply through the early epochs, reaching their best values at epoch 23
(validation loss **0.0430**, validation accuracy **99.23 %**, training accuracy 98.81 %). After
epoch 23 validation performance drifts down (final epoch 31: validation accuracy 98.03 %,
validation loss 0.0758, training accuracy 98.92 %; final gap +0.89 pp), so early stopping stopped
the run at epoch 31 and restored the epoch-23 checkpoint.

### What each experiment shows

* **E2 (no dropout) — validation winner and fastest run.** Removing dropout learns fastest and
  reaches the best validation score in the grid: **99.23 %** validation accuracy and **0.0430**
  validation loss at epoch 23, with **94.17 %** test accuracy, **0.2296** test loss, macro F1
  **94.24 %**, macro AUC **0.9989** and top-5 **98.42 %**. It is also by far the cheapest model
  (31 epochs, ≈ 0.83 h). At its best epoch the train–validation gap is −0.41 pp (augmentation
  active during training); it is the only run whose final-epoch gap turns positive (+0.89 pp) and
  its validation accuracy/loss degrade after epoch 23, so best-checkpoint restoration/early
  stopping matters. Its test accuracy is only 0.45 pp below E1.
* **E1 (reference: BatchNorm + Dropout 0.3 + augmentation + weight decay) — strongest test
  accuracy.** At its best epoch (86, run stopped at 87) it reaches **97.20 %** validation accuracy,
  0.1213 validation loss, **94.62 %** test accuracy and **0.2254** test loss (macro F1 94.62 %,
  macro AUC 0.9991, top-5 98.60 %) — the best test accuracy and test loss of all six. Its training
  accuracy at that epoch is only 85.56 % versus 97.20 % validation (gap −11.64 pp), expected
  because dropout and augmentation are active during the training measurement but disabled on the
  clean validation set. The stronger regularisation makes it much slower (87 epochs, ≈ 2.52 h)
  and lowers its validation peak compared with E2.
* **E3 (Adam, lr 3e-4) — slower convergence, below the reference.** It reaches **96.34 %**
  validation accuracy at epoch 92 (run stopped at 93; best val loss 0.1555) and **92.85 %** test
  accuracy (test loss 0.2697, macro F1 92.87 %, AUC 0.9987, top-5 98.48 %). The 3.3× smaller base
  learning rate makes progress slower; even after 93 epochs it trails E1 (97.20 % val / 94.62 %
  test) and E2 (99.23 % val / 94.17 % test). Its final-epoch train–validation gap is −10.77 pp
  (dropout/augmentation active).
* **E4 (SGD, lr 1e-2, momentum 0.9) — competitive with E3; confounded with learning rate.** It
  reaches **96.14 %** validation accuracy at epoch 90 (run stopped at 93; best val loss 0.1525)
  and **93.10 %** test accuracy (test loss 0.2651, macro F1 93.12 %, AUC 0.9988, top-5 98.62 %).
  That is slightly better than E3 on test and slightly lower on validation, still below E1/E2.
  Because E4 changes both the optimizer and the learning rate relative to E1, the fair conclusion
  is that SGD with momentum and this learning rate catches up with the lower-Adam-LR run but does
  not beat the reference, not that SGD is inherently worse than Adam. Its final-epoch
  train–validation gap is −11.83 pp.
* **E5 (batch 64) — lowest validation score.** It reaches **95.20 %** validation accuracy at epoch
  56 (run stopped at 58; val loss 0.1945) and **92.25 %** test accuracy (test loss 0.2974, macro
  F1 92.26 %, AUC 0.9986, top-5 98.20 %). Doubling the batch size halves the number of optimizer
  updates per epoch, so learning is slower; it finishes as the weakest run on validation. Final
  train–validation gap −11.80 pp.
* **E6 (no augmentation) — validation looks good, test is worst.** With augmentation removed but
  dropout still active (p=0.3), E6 reaches **97.43 %** validation accuracy and **0.1414**
  validation loss at epoch 43 (run stopped at 51), but only **91.22 %** test accuracy with
  **0.3577** test loss (macro F1 91.26 %, macro AUC 0.9979, top-5 97.58 %) — the lowest test
  accuracy and highest test loss of all six. Its validation–test gap is 6.21 pp and its
  final-epoch train–validation gap is −8.94 pp. This is an important reanalysis point: the
  validation split alone preferred the unaugmented training distribution, while test performance
  clearly degraded without augmentation.

### Comparison with the Phase 2 baseline and what helped

| Model | Best epoch | Best val acc | Best val loss | Test loss | Test acc | Precision (macro) | Recall (macro) | F1 (macro) | AUC (macro OvR) | AUC (micro OvR) | Top-5 acc | Trainable params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BaselineCNN (Phase 2)** | 12 | 97.66 % | 0.1685 | 1.2223 | 84.70 % | 86.18 % | 84.70 % | 84.92 % | 0.9918 | 0.9915 | 94.00 % | 595,026 |
| **ImprovedCNN (Phase 3 winner: E2)** | 23 | **99.23 %** | **0.0430** | **0.2296** | **94.17 %** | **94.58 %** | **94.18 %** | **94.24 %** | **0.9989** | **0.9989** | **98.42 %** | 596,434 |

**Improvements of the selected Phase 3 model over Phase 2:**

* **Test accuracy:** 84.70 % → **94.17 %** = **+9.47 pp** (≈ 379 more correctly classified images
  out of 4,000).
* **Macro F1:** 84.92 % → **94.24 %** = **+9.32 pp**.
* **Macro AUC:** 0.9918 → **0.9989** = **+0.0071**; micro AUC 0.9915 → 0.9989.
* **Top-5 accuracy:** 94.00 % → **98.42 %** = **+4.42 pp**.
* **Test loss:** 1.2223 → **0.2296** (≈ 81 % lower); **validation loss:** 0.1685 → 0.0430
  (≈ 74 % lower); **validation accuracy:** 97.66 % → 99.23 % (+1.57 pp).
* **Validation–test gap:** 12.96 pp → **5.06 pp** (reduced by 7.90 pp).
* All six Phase 3 configurations beat the baseline on **test accuracy** (91.22–94.62 % vs
  84.70 %, gains of +6.52 to +9.92 pp) and have lower test loss (0.2254–0.3577 vs 1.2223). Only
  E2 exceeds the baseline's optimistic 97.66 % validation peak (E2 99.23 %; E6 97.43 %, E1
  97.20 %, E3 96.34 %, E4 96.14 %, E5 95.20 % are below it), and five of six also have lower
  validation loss than the baseline (all except E5 at 0.1945 vs 0.1685).

**What helped and how overfitting changed:**

* **Regularisation and augmentation.** The baseline had no regularisation; its validation loss
  became unstable and rose after epoch 12, and its best checkpoint lost 12.96 pp on test. The
  improved models add BatchNorm, dropout 0.3 (except E2), training-only augmentation (except E6)
  and weight decay 1e-4. Every experiment's test accuracy is 6.5–9.9 pp higher than the baseline
  and every test loss is far lower (0.2254–0.3577 vs 1.2223). Their best-epoch train–validation
  gaps are all slightly negative (from −0.41 pp for E2 to −12.53 pp for E5) because dropout and/or
  augmentation make the training measurement harder than the clean validation measurement.
* **Dropout specifically.** Under the unified policy, the dropout ablation `E2_no_dropout` is the
  **validation winner** (99.23 % / 0.0430) and has the second-highest test accuracy (94.17 %,
  0.2296 test loss). Its otherwise-identical counterpart `E1` (dropout 0.3) achieves the best test
  accuracy (94.62 %) and test loss (0.2254) but a lower validation peak (97.20 %), takes ~3× as
  many epochs (87 vs 31) and ~3× the training time. Thus dropout gives a small test gain here
  (0.45 pp, ≈ 18 images, within single-seed noise) at the cost of slower convergence, and this
  grid does **not** show dropout to be necessary for generalisation on Public Figures; unlike the
  earlier fixed-budget snapshot, E2 no longer collapses after an early peak. E2 still shows mild
  late overfitting (validation falls to 98.03 % / loss 0.0758 by epoch 31) and best-checkpoint
  restoration is what preserves its 99.23 % peak.
* **Augmentation.** Comparing E6 (off) with E1 (on) and E2 (on): E6 reaches 97.43 % validation
  accuracy (slightly above E1's 97.20 %), yet its test accuracy is only 91.22 % (vs 94.62 % for
  E1 and 94.17 % for E2) and its test loss is much worse (0.3577 vs 0.2254 / 0.2296). This is the
  clearest augmentation effect in the retrained grid: validation without augmentation is
  optimistic, while augmentation substantially improves test generalisation (E1/E2 are the top
  two test models).
* **Longer training + best-checkpoint restoration.** Under the unified max-100 early-stopping
  policy, actual stopping epochs ranged from 31 (E2) to 93 (E3/E4). The slower convergers E3/E4
  needed 90+ epochs to reach ~96 % validation accuracy; E2 peaked at epoch 23 and was restored
  from that checkpoint after 8 non-improving epochs; E6 peaked at epoch 43 and stopped at 51.
  The Phase 2 baseline similarly peaked at epoch 12 and was restored after early stopping at
  epoch 17, when its validation accuracy had fallen to 92.89 %. Saving and restoring the best
  validation checkpoint is therefore essential for every run.
* **What this grid cannot attribute.** BatchNorm and weight decay are identical in all six
  experiments and were never individually ablated, so their separate contributions are not
  measured here (both are standard stabilising/regularising choices and the whole improved recipe
  is far better than the unregularised baseline). Only one seed was used, so small differences
  (E1 vs E2 on test: 0.45 pp; E3 vs E4: 0.25 pp) are within run-to-run noise. All six runs used
  the same max-100 early-stopping policy, but early stopping makes their actual training lengths
  differ; E4 changes both optimizer and learning rate; the comparisons above are interpreted with
  these limitations in mind.

## Question C — Evaluation of the final Phase 3 model on the test set

Model selection by validation accuracy chose **`E2_no_dropout`** (best validation accuracy
99.23 %, validation loss 0.0430, epoch 23). Its best checkpoint is restored and evaluated on the
same untouched **4,000-image Public Figures test split** (80 images per class); predictions are
the arg-max of the softmax probabilities.

### Overall test metrics

| Metric | Value (from `outputs/phase3/metrics.csv`) |
|---|---:|
| Test loss | **0.2296** |
| Accuracy | **94.17 %** (0.9418) |
| Precision (macro) | 94.58 % (0.9458) |
| Recall (macro) | 94.18 % (0.9418) |
| F1-score (macro) | 94.24 % (0.9424) |
| AUC — one-vs-rest (macro) | **99.89 %** (0.9989) |
| AUC — one-vs-rest (micro) | 99.89 % (0.9989) |
| Top-5 accuracy | **98.42 %** (0.9842) |
| Precision (weighted) | 94.58 % (0.9458) |
| Recall (weighted) | 94.18 % (0.9418) |
| F1-score (weighted) | 94.24 % (0.9424) |

Per-class metrics are saved in `outputs/phase3/per_class_metrics.csv`. The best classes by F1 are
**Simon Cowell** (F1 100 %, precision/recall 100 %) and **Mel Gibson** (F1 100 %, 100 %), followed
by Lucy Liu and Hugh Laurie (98.75 %), Daniel Craig and David Duchovny (98.73 %), Will Smith
(98.16 %) and Oprah Winfrey (98.11 %). The worst classes by F1 are **Jodie Foster** (80.63 %,
precision 69.37 %, recall 96.25 %), **Lindsay Lohan** (87.21 %, precision 81.52 %, recall 93.75 %)
and **Miley Cyrus** (87.36 %, precision 80.85 %, recall 95.00 %), followed by Victoria Beckham
(88.11 %, recall 78.75 %) and Jennifer Lopez (89.87 %). Lindsay Lohan's F1 improved from 62.75 %
in Phase 2 to 87.21 % in Phase 3, but Jodie Foster is now the lowest-F1 class: she has very high
recall and low precision, meaning she attracts many other identities.

### Confusion matrix

![Phase 3 final model — test confusion matrix (row-normalised)](../outputs/phase3/confusion_matrix.png)

Raw counts and row-normalised values are in `outputs/phase3/confusion_matrix.csv` and
`confusion_matrix_normalized.csv`. The top five off-diagonal confusions
(`outputs/phase3/top_confusions.csv`) are:

| True class | Predicted class | Count |
|---|---|---:|
| Halle Berry | Jennifer Aniston | 5 |
| Sharon Stone | Jodie Foster | 4 |
| Gwyneth Paltrow | Jodie Foster | 4 |
| Jennifer Aniston | Jodie Foster | 3 |
| Meryl Streep | Katherine Heigl | 3 |

Three further pairs also occur 3 times (Sharon Stone → Lindsay Lohan, Julia Roberts → Katherine
Heigl and Meryl Streep → Jodie Foster). Compared with the baseline, the largest error cell dropped
from 9 images to 5, the errors are more spread out, and Lindsay Lohan is no longer the dominant
attractor — Jodie Foster now is.

### ROC curves

![Phase 3 final model — test ROC curves (one-vs-rest)](../outputs/phase3/roc_curves.png)

Macro-average AUC = **0.9989**; micro-average AUC = **0.9989**. The classes with the lowest
one-vs-rest AUC are **John Travolta** (0.9939), **Halle Berry** (0.9946), **Hugh Grant** (0.9951)
and **Cristiano Ronaldo** (0.9953). Even the lowest class AUC is well above the baseline's lowest
(Halle Berry 0.9664).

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

* **Overall behaviour.** The final model reaches **94.17 %** test accuracy, macro precision
  **94.58 %**, macro recall **94.18 %**, macro F1 **94.24 %**, macro AUC **0.9989** and top-5
  accuracy **98.42 %** (test loss **0.2296**). Compared with its 99.23 % best validation accuracy,
  the **5.06 pp** validation–test gap is much smaller than the baseline's 12.96 pp gap, though it
  is still partly due to selecting the best epoch on the same 3,500-image validation set. The test
  set was never used to choose the model; its 4,000-image result is the honest generalisation
  estimate. Against Phase 2, the final model improves test accuracy by +9.47 pp, macro F1 by
  +9.32 pp, top-5 accuracy by +4.42 pp and macro AUC by +0.0071, while cutting test loss from
  1.2223 to 0.2296.
* **Most confused classes.** The largest confusion cells are **Halle Berry → Jennifer Aniston**
  (5 images), **Sharon Stone → Jodie Foster** (4), **Gwyneth Paltrow → Jodie Foster** (4),
  **Jennifer Aniston → Jodie Foster** (3), **Meryl Streep → Katherine Heigl** (3), plus three more
  pairs at 3. The lowest recall classes are **Victoria Beckham** (78.75 %), **Halle Berry**
  (83.75 %) and **Meryl Streep** (86.25 %); the lowest F1 classes are Jodie Foster (80.63 %),
  Lindsay Lohan (87.21 %) and Miley Cyrus (87.36 %). Jodie Foster has high recall (96.25 %) but
  very low precision (69.37 %), acting as a strong attractor; Victoria Beckham has perfect
  precision (100 %) but low recall (78.75 %). Errors are concentrated among visually similar
  identities, consistent with the Phase 1 observation that hairstyle, age/gender presentation and
  face shape are the main cues; the improved optimisation and regularisation reduce but do not
  eliminate these lookalike confusions.
* **ROC-AUC and top-5.** Macro AUC (0.9989) is again much higher than top-1 accuracy (94.17 %)
  because one-vs-rest AUC measures ranking of each class against the other 49 classes over all
  thresholds, not whether the true class is the single arg-max. Confusions are typically swaps
  between two lookalikes while the true identity still ranks above the remaining 48 classes; hence
  AUC stays near 1 and top-5 accuracy is 98.42 %. It does not contradict the 5.8 % top-1 error
  rate — it shows that when the model errs, its second choice is often another visually similar
  celebrity rather than a random class. The same 4,000-image test set is used here for the final
  model and for the Phase 2 baseline in the comparison above.
* **Comparison with Phase 2 error patterns.** The baseline's top confusions were Sharon Stone /
  Miley Cyrus (9 images each) and Eva Mendes (8) → Lindsay Lohan, and its worst F1 was Lindsay
  Lohan (62.75 %). In Phase 3 E2 the largest cell is 5 images and Lindsay Lohan's F1 is 87.21 %.
  The improved model also raises macro AUC from 0.9918 to 0.9989 and top-5 accuracy from 94.00 %
  to 98.42 %, showing better ordering of the correct identity even when the top-1 prediction is a
  lookalike. Because E1 and E2 differ by only 0.45 pp on test (≈ 18 images) with one seed, E1's
  slightly higher test accuracy should not be over-interpreted; the validation-selected E2 is the
  model reported as the final Phase 3 model per the protocol.

---

# Phase 4 — Model interpretation (10 points)

This phase interprets the **saved best Phase 3 model** (`ImprovedCNN`, experiment
`E2_no_dropout`, 596,434 trainable parameters, best epoch 23, validation accuracy 99.23 %,
test accuracy 94.17 %) **without retraining and without modifying its weights**.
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

Because the source model is `E2_no_dropout`, its backbone contains no dropout modules, so the
module indices are those recorded in `outputs/phase4/run_info.json` and
`outputs/phase3/architecture.txt` (`features.0, 3, 7, 10, 14, 17, 21` convolutions; ReLUs at
`features.2, 5, 12, 16, 19, 23`).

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
one RGB image; each kernel is averaged over its input channels and displayed as a diverging heatmap
(blue = negative mean weight, red = positive). `outputs/phase4/filter_stats.csv` stores the full
statistics (mean, standard deviation, minimum, maximum, fraction of near-zero weights and
per-filter L2 norms):

| Stage | Layer | Module | In → Out | Filters | Weight std | Fraction abs(w) < 0.01 | Mean filter L2 (min–max) |
|---|---|---|---:|---:|---:|---:|---:|
| Early | Block 1 · Conv1 (stride 2) | `features.0` | 3 → 32 | 32 | 0.1210 | 6.71 % | 0.627 (0.518–0.731) |
| Early | Block 1 · Conv2 | `features.3` | 32 → 32 | 32 | 0.1000 | 8.54 % | 1.693 (1.301–1.957) |
| Middle | Block 2 · Conv1 | `features.7` | 32 → 64 | 64 | 0.0906 | 9.01 % | 1.540 (1.185–1.936) |
| Middle | Block 3 · Conv2 | `features.17` | 128 → 128 | 128 | 0.0712 | 11.12 % | 2.438 (1.898–2.881) |
| Late | Block 4 · Conv1 | `features.21` | 128 → 256 | 256 | 0.0482 | 17.57 % | 1.634 (1.392–1.902) |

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
and a few respond to corner-like or T-junction arrangements of colours. These are the classic
low-level face-recognition primitives needed to describe eye boundaries, eyebrows, lips, nostrils
and hair/background contours. In the deeper layers the channel-averaged 3×3 kernels still show
**structured signed patterns** (opposing positive and negative rows, columns, corners and
centre-surround shapes), but they look noisier and are smaller in magnitude. This is expected
because a deep kernel acts on many abstract input channels whose signs can cancel when averaged:
the average over input channels is only a visual summary, and the effective operation depends on
which upstream channels are active for a given image. Quantitatively, the weight standard deviation
falls from 0.121 in the first layer to 0.048 in block 4 and the fraction of near-zero weights rises
from 6.7 % to 17.6 %, while L2 norms stay healthy (1.63 on average at block 4). Block 3 conv2 has
the largest mean filter norm (2.44) and the tightest spread (1.90–2.88), whereas block 2 conv1 has
the widest spread (1.19–1.94). None of the kernels has collapsed to zero, and even the late layer
keeps 82.4 % of its weights above 0.01 in magnitude.

### Feature maps across depth

Forward hooks capture ReLU activations at six layers, spanning early (`features.2`, `features.5`),
middle (`features.12`, `features.16`, `features.19`) and late (`features.23`) depth. Statistics
were averaged over the 12 selected test images (6 correctly classified + 6 misclassified; Section
B below):

| Stage | Layer | Module | Shape (C × H × W) | Positive frac. | Near-zero frac. | Mean activation | Mean max | Channel-mean std |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Early | Block 1 · Conv1 + ReLU | `features.2` | 32 × 112 × 112 | 0.494 | 0.542 | 0.332 | 8.60 | 0.268 |
| Early | Block 1 · Conv2 + ReLU | `features.5` | 32 × 112 × 112 | 0.482 | 0.567 | 0.251 | 7.60 | 0.130 |
| Middle | Block 2 · Conv2 + ReLU | `features.12` | 64 × 56 × 56 | 0.370 | 0.664 | 0.167 | 5.33 | 0.079 |
| Middle | Block 3 · Conv1 + ReLU | `features.16` | 128 × 28 × 28 | 0.285 | 0.736 | 0.118 | 3.93 | 0.048 |
| Middle | Block 3 · Conv2 + ReLU | `features.19` | 128 × 28 × 28 | 0.132 | 0.881 | 0.042 | 3.37 | 0.022 |
| Late | Block 4 · Conv1 + ReLU | `features.23` | 256 × 14 × 14 | 0.439 | 0.607 | 0.666 | 15.75 | 0.345 |

`feature_maps_early.png`, `feature_maps_middle.png` and `feature_maps_late.png` show the first 16
channels for one correctly classified test image (Kate Winslet, test index 2004);
`feature_maps_comparison.png` shows how the channel-mean activation map of four test images
changes from early to middle to late layers.

![Phase 4 — early feature maps (block 1 conv1 + ReLU, 32 × 112 × 112, first 16 channels)](../outputs/phase4/feature_maps_early.png)

![Phase 4 — middle feature maps (block 3 conv1 + ReLU, 128 × 28 × 28, first 16 channels)](../outputs/phase4/feature_maps_middle.png)

![Phase 4 — late feature maps (block 4 conv1 + ReLU, 256 × 14 × 14, first 16 channels)](../outputs/phase4/feature_maps_late.png)

![Phase 4 — channel-mean activation maps for four test images across early / middle / late layers](../outputs/phase4/feature_maps_comparison.png)

**What the feature maps show.** Early feature maps are **dense, high-resolution and
edge/texture-like**: at 112 × 112 they preserve the face outline, eye sockets, eyebrows, nose,
lips, teeth, hair strands and earrings, with roughly half of their entries positive and 54–57 %
near zero. Individual channels are selective to different structures — some respond strongly to
the eyes, some to the mouth/lips, some to vertical facial contours or brightness gradients. At the
middle stages the spatial grid shrinks to 56 × 56 and then 28 × 28: the maps become **sparser and
more semantic**, with positivity falling to 37.0 % (`features.12`), 28.5 % (`features.16`) and
13.2 % (`features.19`), highlighting the eyes and mouth as coarse blobs. Unlike the earlier
dropout-heavy snapshot, there is **no completely dead ReLU stage** here: even the sparsest layer
`features.19` remains active (mean 0.042, max 3.37), and the late layer (`features.23`, 14 × 14 ×
256) recovers strong, sparsely distributed face activations (43.9 % positive, mean 0.666, max
15.75). The channel-mean maps in `feature_maps_comparison.png` show the face layout rather than
pixel-level texture, and the late layer has the highest channel-mean std (0.345), indicating
strong channel selectivity.

**Early versus deep features and identity justifiability.** The hierarchy is clearly visible in
the numbers and pictures: early layers have **high spatial resolution and few channels**
(112 × 112 × 32) and capture generic, identity-agnostic facial structure shared by all 50 people;
middle layers trade resolution for channels (28 × 28 × 128) and combine those primitives into
coarse facial parts and configurations; the late layer is **spatially tiny and wide**
(14 × 14 × 256) and its channel-mean maps and channel selectivity indicate identity-specific,
class-relevant combinations. This mirrors the Phase 1 finding that face shape, eyes/eyebrows and
mouth appearance are the discriminative cues for these 50 identities. The filters and feature maps
therefore **justify using a CNN for identity recognition**: the network builds a hierarchy from
local edges/colour blobs to global face structure, and (as shown with Grad-CAM below) its decision
evidence sits on facial features rather than the background. At the same time, no single filter or
feature-map channel "is" a person: identity evidence is distributed across many channels and is
only assembled by global average pooling and the linear classifier, which is consistent with the
94.17 % test accuracy and the remaining lookalike confusions reported in Phase 3.

## Question B — Grad-CAM and occlusion sensitivity

### Selected test images and methods

The 12 test images are chosen deterministically (seed 429) from the saved Phase 3
`outputs/phase3/test_predictions.csv`: six correctly classified images from six distinct
identities (random class/image choice with the project seed) and the six **most confident
misclassifications** (highest predicted-class confidence among errors). The first three correct
and first three misclassified images are also used for occlusion sensitivity (6 images total).

| # | Test index | True label | Predicted label | Confidence | Role | Used for occlusion |
|---:|---:|---|---|---:|---|---|
| 1 | 2004 | Kate Winslet | Kate Winslet | 0.9897 | correct | yes |
| 2 | 83 | Clive Owen | Clive Owen | 0.9993 | correct | yes |
| 3 | 668 | David Duchovny | David Duchovny | 0.9962 | correct | yes |
| 4 | 923 | George Clooney | George Clooney | 0.9400 | correct | no |
| 5 | 961 | Gwyneth Paltrow | Gwyneth Paltrow | 0.8603 | correct | no |
| 6 | 1973 | Julia Roberts | Julia Roberts | 0.9943 | correct | no |
| 7 | 1050 | Halle Berry | Salma Hayek | 0.9908 | misclassified | yes |
| 8 | 727 | Drew Barrymore | Jodie Foster | 0.9903 | misclassified | yes |
| 9 | 1440 | Jennifer Lopez | Jennifer Love Hewitt | 0.9843 | misclassified | yes |
| 10 | 340 | Cristiano Ronaldo | John Travolta | 0.9822 | misclassified | no |
| 11 | 3826 | Uma Thurman | Jodie Foster | 0.9792 | misclassified | no |
| 12 | 3799 | Uma Thurman | Nicole Kidman | 0.9782 | misclassified | no |

**Grad-CAM** (Selvaraju et al., 2017) is computed for the **predicted class** at the last
convolution block ReLU (`features.23`, 14 × 14 × 256). For feature maps `A_k` and the gradient of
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
| 2004 | Kate Winslet → Kate Winslet | 0.9897 | (0.676, 0.319) | 0.253 | 0.508 |
| 83 | Clive Owen → Clive Owen | 0.9993 | (0.681, 0.319) | 0.256 | 0.560 |
| 668 | David Duchovny → David Duchovny | 0.9962 | (0.819, 0.324) | 0.365 | 0.442 |
| 923 | George Clooney → George Clooney | 0.9400 | (0.681, 0.319) | 0.256 | 0.500 |
| 961 | Gwyneth Paltrow → Gwyneth Paltrow | 0.8603 | (0.181, 0.324) | 0.365 | 0.662 |
| 1973 | Julia Roberts → Julia Roberts | 0.9943 | (0.252, 0.252) | 0.350 | 0.401 |
| 1050 | Halle Berry → Salma Hayek | 0.9908 | (0.248, 0.176) | 0.410 | 0.402 |
| 727 | Drew Barrymore → Jodie Foster | 0.9903 | (0.252, 0.252) | 0.350 | 0.568 |
| 1440 | Jennifer Lopez → Jennifer Love Hewitt | 0.9843 | (0.252, 0.748) | 0.350 | 0.396 |
| 340 | Cristiano Ronaldo → John Travolta | 0.9822 | (0.605, 0.462) | 0.112 | 0.557 |
| 3826 | Uma Thurman → Jodie Foster | 0.9792 | (0.319, 0.252) | 0.307 | 0.684 |
| 3799 | Uma Thurman → Nicole Kidman | 0.9782 | (0.252, 0.319) | 0.307 | 0.487 |

Group summary (`gradcam_summary.csv`; coordinates are normalised to [0, 1], centre = (0.5, 0.5)):

| Group | n | Mean confidence | Mean central-box CAM mass (chance 0.36) | Mean peak distance from centre |
|---|---:|---:|---:|---:|
| Correct | 6 | 0.9633 | 0.5121 | 0.3073 |
| Misclassified | 6 | 0.9842 | 0.5158 | 0.3060 |
| All | 12 | 0.9737 | 0.5139 | 0.3067 |

**Which regions the model uses.** Across all 12 images, **51.4 %** of the Grad-CAM mass lies in
the central 60 % × 60 % box, well above the 36 % expected for a uniform (spatially uninformative)
map, and the mean CAM peak is only 0.307 (normalised units) from the image centre. Visually, the
hot spots are concentrated on the **eyes and eyebrows** (often both eyes), with secondary
activation on the **mouth/lips and chin**, and little evidence on background corners or image
borders. For example, Kate Winslet's map highlights the eye region and face centre (central mass
0.508); Clive Owen's map is strongly central (0.560); Gwyneth Paltrow has the highest central
mass among the correct samples (0.662); Uma Thurman → Jodie Foster has the highest overall
central mass (0.684), concentrated on the face despite the wrong predicted identity. This is
consistent with a face recogniser that reads identity from the eye/brow and mouth region — the
same cues a person would use — rather than from image artefacts.

**Correct versus misclassified images.** The six misclassifications are the model's *most
confident* errors (mean confidence 0.9842 vs 0.9633 for correct images), so they are deliberately
hard cases. Their Grad-CAM maps still sit on the face (central mass 0.5158, essentially the same as
0.5121 for correct images; mean peak distance 0.306 vs 0.307) and mostly highlight eyes and
eyebrows. Examples include Halle Berry → Salma Hayek on the eye/face area (peak (0.248, 0.176),
central mass 0.402), Drew Barrymore → Jodie Foster on both eyes/face (0.568) and Uma Thurman →
Jodie Foster on the central face (0.684). Cristiano Ronaldo → John Travolta has the peak closest
to the centre of all 12 images (distance 0.112, mass 0.557). Thus the errors are **not** caused by
the model looking at the background or at spurious corners; the network looks at the right facial
regions but maps the facial appearance to the wrong identity — exactly the lookalike confusions
observed in Phase 3 (Jodie Foster as a frequent attractor, Halle Berry → Jennifer Aniston/Salma
Hayek, Uma Thurman → Jodie Foster/Nicole Kidman). Jennifer Lopez → Jennifer Love Hewitt has its
peak low in the image (0.252, 0.748), on the mouth/chin/neck area, showing that a wrong identity
can be driven by a subset of facial features rather than the whole face.

### Occlusion sensitivity results and agreement with Grad-CAM

![Phase 4 — occlusion sensitivity triptych (input, predicted-class probability drop, overlay) for 3 correct and 3 misclassified test images](../outputs/phase4/occlusion_examples.png)

| Test index | True → Predicted | Confidence / base prob. | Max probability drop | Mean positive drop | Fraction of positive cells | Central-box positive-drop share (60 %) | Pearson r vs Grad-CAM | Top-25 % mask IoU |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2004 | Kate Winslet → Kate Winslet | 0.9897 | 0.2295 | 0.0138 | 0.633 | 0.656 | 0.564 | 0.529 |
| 83 | Clive Owen → Clive Owen | 0.9993 | 0.0066 | 0.0008 | 0.714 | 0.602 | 0.642 | 0.444 |
| 668 | David Duchovny → David Duchovny | 0.9962 | 0.0612 | 0.0050 | 0.816 | 0.535 | 0.294 | 0.130 |
| 1050 | Halle Berry → Salma Hayek | 0.9908 | 0.1170 | 0.0104 | 0.653 | 0.437 | 0.580 | 0.300 |
| 727 | Drew Barrymore → Jodie Foster | 0.9903 | 0.1812 | 0.0148 | 0.612 | 0.729 | 0.636 | 0.300 |
| 1440 | Jennifer Lopez → Jennifer Love Hewitt | 0.9843 | 0.3746 | 0.0286 | 0.694 | 0.567 | 0.468 | 0.368 |

Group summary (`occlusion_summary.csv`):

| Group | n | Mean confidence | Mean max probability drop | Mean positive drop | Central-box positive-drop share (chance 0.36) | Pearson r vs Grad-CAM | Top-25 % mask IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correct | 3 | 0.9951 | 0.0991 | 0.0066 | 0.5978 | 0.5003 | 0.3681 |
| Misclassified | 3 | 0.9885 | 0.2242 | 0.0180 | 0.5773 | 0.5612 | 0.3228 |
| All | 6 | 0.9918 | 0.1617 | 0.0123 | 0.5875 | 0.5307 | 0.3455 |

**What occlusion shows.** Positive-drop attribution is again concentrated in the central face:
**58.8 %** of the positive drop lies in the central 60 % × 60 % box (chance 0.36), and 68.7 % of
the 49 patch positions have a positive drop on average, meaning hiding most individual patches
slightly reduces the predicted-class probability. The clearest localisation is for **Jennifer
Lopez → Jennifer Love Hewitt** (confidence 0.9843): occluding a patch drops the predicted-class
probability by **0.375**, the largest single effect in the study, and its positive drop is
concentrated in the central face (central share 0.567). **Drew Barrymore → Jodie Foster** shows
the next largest drop (0.181, central share 0.729, the highest central share). For the
near-saturated correct samples (confidence ≥ 0.9897) the maximum probability drop is smaller
(0.0066 for Clive Owen, 0.0612 for David Duchovny, 0.2295 for Kate Winslet), because the softmax
probability is already close to 1.0 and has less room to fall; `occlusion_examples.png` therefore
has low contrast for the most confident samples even when the relative 7 × 7 pattern still has
structure. The occlusion map should be read as a **coarse, probability-scale** sensitivity
measure (7 × 7 blocks of 32 × 32 pixels), not as a pixel-accurate segmentation.

**Agreement between Grad-CAM and occlusion.** The two explanation methods agree moderately:
across the 6 images the mean Pearson correlation between the Grad-CAM and occlusion grids is
**0.531** (correct 0.500, misclassified 0.561) and the mean top-25 % attribution-mask IoU is
**0.345** (correct 0.368, misclassified 0.323). Agreement is strongest for Clive Owen (r = 0.642),
Drew Barrymore → Jodie Foster (r = 0.636) and Kate Winslet (IoU = 0.529), and weakest for David
Duchovny (r = 0.294, IoU = 0.130). Because both methods highlight the central face region more
than chance while differing in fine pattern, the safest conclusion is that **both converge on the
central face as the main evidence region, with Grad-CAM giving smoother, more eye-focused maps and
occlusion giving coarser, occasionally saturation-limited maps**.

### What the interpretation shows and its limitations

* **Identity evidence is facial and hierarchical.** Filters progress from colour/edge primitives
  to abstract signed patterns; feature maps progress from dense, detailed face contours to sparse,
  coarse face-layout representations (with the late layer strongly active and channel-selective);
  Grad-CAM and occlusion both place most attribution on the eyes/eyebrows and mouth in the central
  face. This supports that the 94.17 % test accuracy comes from facial structure, not background
  shortcuts.
* **Misclassifications are face-driven, not background-driven.** The most confident errors have
  central-face attribution comparable to correct images (Grad-CAM central mass 0.5158 vs 0.5121;
  occlusion central share 0.577 vs 0.598); they appear to be genuine lookalike confusions among
  identities with similar appearance, consistent with the Phase 3 confusion analysis.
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
`E2_no_dropout`, 596,434 trainable parameters, 50 Public Figures classes, no dropout layers in
the source backbone, best epoch 23, validation accuracy 99.23 %, test accuracy 94.17 %) to the
**11-class Celebrity Faces** dataset and studies whether MTCNN face detection preprocessing
helps. `src.phase5.run_phase5`:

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

The classifier head is trained for at most 150 epochs (Adam, lr 1e-3, weight decay 1e-5, batch 32,
head dropout 0.3) with early stopping on validation accuracy (`min_delta = 0.002`, `patience = 25`);
it selected **epoch 86** (validation loss 1.8664, validation accuracy 37.22 %) and stopped early at
epoch 111. All results are in `outputs/phase5/`.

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

### Why the classifier-head training curve fluctuates more than Phases 2/3

The Phase 5 plot looks more jagged than the Phase 2 baseline and Phase 3 `E2_no_dropout` plots, but
this is **not mainly because the trainable head has fewer parameters** (2,827 vs 595,026). It is a
combination of the much smaller dataset and the fact that only a linear probe on frozen, weakly
separating features is being trained:

* **Coarse validation accuracy:** the validation split has **180** images, so one image is
  **0.556 pp**, versus **0.029 pp** on the 3,500-image validation set used in Phases 2/3 (19.4×
  coarser). A ±2 pp wiggle is only 3–4 images changing class.
* **Long plateau near chance:** from epoch 61–111 the head sits at 34.4 % ± 1.3 pp validation
  accuracy (range 31.1–37.2 %), so the same absolute noise is much more visible than during the
  rapid climb of Phase 2/3. The mean absolute epoch-to-epoch validation change is **1.43 pp** in
  Phase 5, compared with **1.36 pp** for the 87-epoch Phase 3 `E1` run, 4.01 pp for `E2` and
  7.41 pp for the 17-epoch Phase 2 run — Phase 2 actually moved *more* per epoch, it just finished
  before the noise became visually prominent.
* **Small training set and dropout noise:** 840 training images with batch size 32 is only
  **27 optimiser steps per epoch** (vs 438 for Phases 2/3), and `Dropout(0.3)` masks 30 % of the
  256 frozen features on every step. Training accuracy itself moves by 1.46 pp per epoch on
  average, confirming that the wiggle is optimiser/dropout noise rather than a validation-only
  artefact. A constant Adam LR of 1e-3 with early-stopping patience 25 then keeps training for 25
  epochs after the best epoch (86), so the plateau is shown for a long time.
* **Frozen features cannot separate the 11 new identities well:** the head reaches only ~33–35 %
  validation accuracy, so small changes in the decision boundary flip several held-out images. A
  high-capacity model would not remove this validation noise; matching the feature domain would.

| Metric (original test set) | Value |
|---|---:|
| Test loss | 1.8872 |
| Accuracy | 33.33 % |
| Precision (macro) | 0.3356 |
| Recall (macro) | 0.3030 |
| F1-score (macro) | 0.3003 |
| AUC (macro, one-vs-rest) | 0.8017 |
| Top-5 accuracy | 83.89 % |

Per-class, **Scarlett Johansson** (F1 0.506, precision 0.408, recall 0.667) and **Megan Fox**
(F1 0.381, precision 0.667, recall 0.267) transfer best, followed by Robert Downey Jr (0.370),
Denzel Washington (0.359) and Tom Hanks (0.324); **Sandra Bullock** (F1 0.087, precision 0.125,
recall 0.067) and **Johnny Depp** (F1 0.148, precision 0.167, recall 0.133) transfer worst.
No class has zero recall, but every class has many errors. The confusion structure is dominated by
the largest class: **49 test images are predicted as Scarlett Johansson** (precision 0.408, recall
0.667), including 7 Sandra Bullock and 7 Jennifer Lawrence images; the largest cells are Sandra
Bullock → Scarlett Johansson (7), Jennifer Lawrence → Scarlett Johansson (7), Scarlett Johansson →
Jennifer Lawrence (4), Robert Downey Jr → Denzel Washington (4), Tom Hanks → Denzel Washington (4),
Johnny Depp → Tom Hanks (4), Johnny Depp → Brad Pitt (4), Megan Fox → Robert Downey Jr (4) and
Brad Pitt → Scarlett Johansson (4).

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
| Jennifer Lawrence | 100 | 100 | 0 | 1.00 | 1.17 | 11 |
| Johnny Depp | 100 | 100 | 0 | 1.00 | 1.16 | 13 |
| Megan Fox | 100 | 100 | 0 | 1.00 | 1.00 | 0 |
| Natalie Portman | 100 | 100 | 0 | 1.00 | 1.08 | 6 |
| Robert Downey Jr | 100 | 100 | 0 | 1.00 | 1.33 | 16 |
| Sandra Bullock | 100 | 100 | 0 | 1.00 | 1.23 | 15 |
| Scarlett Johansson | 200 | 200 | 0 | 1.00 | 1.15 | 24 |
| Tom Hanks | 100 | 99 | 1 | 0.99 | 1.03 | 3 |
| **Total** | **1200** | **1199** | **1** | **0.999** | **1.14** | **113** |

![Phase 5 — MTCNN detection and cropping examples (green = detected box)](../outputs/phase5/face_detection_grid.png)

## Question D — evaluation on the MTCNN-processed test set (identical split)

The **same** transfer model (frozen backbone + trained head) is re-run on the MTCNN-cropped test
images, which keep the original class folders and file names, so the test set is identical by
construction.

| Metric (MTCNN test set) | Value |
|---|---:|
| Test loss | 1.7511 |
| Accuracy | 42.22 % |
| Precision (macro) | 0.4300 |
| Recall (macro) | 0.3879 |
| F1-score (macro) | 0.3643 |
| AUC (macro, one-vs-rest) | 0.8613 |
| Top-5 accuracy | 86.11 % |

Per-class, the strongest classes after MTCNN are **Denzel Washington** (F1 0.846, precision
1.000, recall 0.733), **Megan Fox** (F1 0.583, precision 0.778, recall 0.467), **Scarlett
Johansson** (F1 0.539, precision 0.407, recall 0.800), **Tom Hanks** (F1 0.468, precision 0.344,
recall 0.733) and **Natalie Portman** (F1 0.450, precision 0.360, recall 0.600). The weakest are
**Sandra Bullock** (F1 0.000, recall 0.000) and **Brad Pitt** (F1 0.000, recall 0.000), followed by
**Johnny Depp** (F1 0.214, recall 0.200), **Jennifer Lawrence** (F1 0.222, precision 0.667 but
recall 0.133) and **Angelina Jolie** (F1 0.303). The confusion structure still concentrates on
**Scarlett Johansson** (**59 test images predicted as her**, recall 0.800, precision 0.407),
followed by Tom Hanks (32 predictions) and Natalie Portman (25); the largest confusion cells are
Jennifer Lawrence → Scarlett Johansson (13), Brad Pitt → Tom Hanks (6), Brad Pitt → Scarlett
Johansson (6), Robert Downey Jr → Johnny Depp (6), Sandra Bullock → Natalie Portman (5), Sandra
Bullock → Scarlett Johansson (5) and Megan Fox → Tom Hanks (5).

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
| Original Celebrity Faces | 1.8872 | 33.33 % | 0.3356 | 0.3030 | 0.3003 | 0.8017 | 83.89 % |
| MTCNN-processed Celebrity Faces | 1.7511 | 42.22 % | 0.4300 | 0.3879 | 0.3643 | 0.8613 | 86.11 % |
| **Δ (processed − original)** | −0.1361 | **+8.89 pp** | +0.0944 | +0.0849 | +0.0640 | +0.0596 | +2.22 pp |

* **The frozen backbone transfers only weakly on the original frames.** Training just the new head
  reaches **33.33 %** accuracy (macro-F1 0.300, macro-AUC 0.802, top-5 83.89 %) against a **9.1 %**
  chance level. The source `ImprovedCNN` was trained *from scratch* on the 50 Public Figures
  identities, so its 256-d GAP features encode *those* people rather than generic face structure;
  the eleven Celebrity Faces identities are unseen and come from a different image style. This is a
  property of the features, not a training artefact: the macro-AUC (0.80) is far above chance and
  the linear probe early stopped at epoch 111 (best epoch 86 with 37.22 % validation accuracy), but
  most confusions collapse onto the dominant **Scarlett Johansson** class (49 test images predicted
  as her) and several identities remain very weak.
* **MTCNN face detection clearly helped with this source model (33.33 % → 42.22 %, +8.89 pp).**
  Detection was almost perfect (1,199 / 1,200 = 99.92 %; the single miss is a Tom Hanks image that
  falls back to the resized original), and 113 images contained several faces, from which the
  largest was selected. The gain is consistent across the macro metrics: test loss falls from 1.8872
  to 1.7511, macro precision rises 0.3356 → 0.4300, macro recall 0.3030 → 0.3879, macro F1 0.3003 →
  0.3643, macro AUC 0.8017 → 0.8613 and top-5 83.89 % → 86.11 %. In absolute terms +8.89 pp on
  180 test images is +16 correctly classified images (one image = 0.56 pp). The likely reason is
  that MTCNN cropping removes peripheral clutter and **centres and scale-normalises** the face
  consistently relative to the tightly cropped Public Figures images the backbone was trained on
  (their framing is measured in Question F). Individual classes respond differently: Denzel
  Washington improves strongly (F1 0.359 → 0.846, precision 1.000), Megan Fox (0.381 → 0.583),
  Tom Hanks (0.324 → 0.468), Natalie Portman (0.261 → 0.450) and Scarlett Johansson
  (0.506 → 0.539) also improve, while Brad Pitt and Sandra Bullock collapse to F1 0.000 and
  Jennifer Lawrence falls from 0.320 to 0.222 (13 of her 15 images are sent to Scarlett
  Johansson). With only 180 test images, one seed and a frozen backbone, the exact size of the
  gain is noisy, but the direction is consistent across loss, accuracy, macro-F1, AUC and top-5.
* **Correction: the Public Figures source images are already tight face-only crops.** Measuring
  the MTCNN boxes on a deterministic Public Figures test sample gives a mean box width of
  **1.32×** and height of **1.77×** the image (mean area **2.40×** the frame; MTCNN's face box is
  larger than the image itself for every detected sample, and covers the full frame for 90.8 % of
  them). The original Celebrity Faces images, by contrast, have boxes covering only **0.35×**
  width and **0.44×** height (area **0.17×** of the frame). So the source dataset has essentially
  **no hair/background framing to fix** and can be regarded as already tightly cropped; running
  MTCNN on Public Figures with the default margin would mostly just return the whole image.
  The earlier suggestion that the source was trained on "full scenes/full frames with background
  and hair" was therefore wrong. Whether making Celebrity Faces *even tighter* than the detected
  face box would match the Public Figures domain better is tested directly in Question F.
* **The natural next step is still fine-tuning, not only earlier face detection.** Face detection
  before Phase 1/2 would have been nearly a no-op on Public Figures (Question F); a more promising
  route is to **unfreeze the last convolutional block** and fine-tune it on Celebrity Faces (or to
  standardise framing/alignment consistently in both domains and retrain the source with that
  pipeline). The pipeline in `src/phase5.py` exposes the frozen-feature extraction and model
  rebuild helpers needed for this.

## Question F — follow-up: how tight should the MTCNN crop be?

The Phase 1–4 Public Figures images are already single-face, tightly cropped pictures without
much hair or background. To test whether making the Celebrity Faces crops *more like that* helps
the frozen source features, `src.phase5.run_margin_experiment` (also callable via
`python -m src.phase5 --margin-sweep-only`) keeps the MTCNN detector settings fixed
(`thresholds=[0.6, 0.7, 0.7]`, `keep_all=True`) and sweeps the **crop margin** around the detected
face box over `−0.20, −0.10, 0.00, +0.10, +0.20, +0.25, +0.30, +0.40, +0.60`. A **negative**
margin crops *inside* the detected box (tighter, removing hair/ears/forehead/border), while a
positive margin adds context around the face; the default used in Questions C–E is `+0.25`
(face box fills 2/3 of the output frame). The same frozen transfer model and the identical
180-image validation / 180-image test splits are used. Results are saved under
`outputs/phase5/margin_experiment/` (`framing_stats.csv`, `margin_sweep.csv`,
`margin_sweep.png`, `margin_examples.png`).

### Framing comparison

MTCNN box coverage relative to the image frame (box width/height divided by image width/height;
values > 1 mean the face box is larger than the whole image):

| Dataset | Images | Detected | Box width frac (mean / median) | Box height frac (mean / median) | Box area frac (mean / median) | Area > 1 | Box covers frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| Public Figures (test sample) | 100 | 98 | 1.321 / 1.324 | 1.770 / 1.739 | 2.395 / 2.281 | 100 % | 90.8 % |
| Celebrity Faces (original) | 1,200 | 1,199 | 0.353 / 0.347 | 0.443 / 0.431 | 0.173 / 0.152 | 0.33 % | 0.33 % |
| MTCNN crop, margin −0.20 (expected box / output frame) | 1,200 | 1,199 | 1.667 | 1.667 | 2.778 | — | — |
| MTCNN crop, margin 0.00 (expected) | 1,200 | 1,199 | 1.000 | 1.000 | 1.000 | — | — |
| MTCNN crop, margin +0.25 (expected) | 1,200 | 1,199 | 0.667 | 0.667 | 0.444 | — | — |
| MTCNN crop, margin +0.60 (expected) | 1,200 | 1,199 | 0.455 | 0.455 | 0.207 | — | — |

The Public Figures images are not merely "face-only": on average MTCNN's own face box is
**larger** than the image (area ≈ 2.4× the frame), which means those images are already cropped
tighter than MTCNN's face box. A margin of about **−0.20** on Celebrity Faces (box area 2.78×
frame) is the closest match to that framing. Expected coverage is `1 / (1 + 2·margin)` for width
and height when clipping at the image border is ignored.

![Public Figures vs Celebrity Faces framing and MTCNN margin examples](../outputs/phase5/margin_experiment/margin_examples.png)

### Margin sweep results

The sweep evaluates the same saved transfer model on on-the-fly crops of the original images
(no JPEG re-encoding), so the `+0.25` row is essentially the Question D processed result
(42.22 % accuracy; the tiny difference in macro-F1/AUC comes from avoiding the re-encoded JPEG
copy used for the saved processed dataset).

| Crop | Margin | Val accuracy | Test accuracy | Test loss | Test macro-F1 | Test macro-AUC | Test top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (no crop) | — | 37.22 % | 33.33 % | 1.8872 | 0.3003 | 0.8017 | 83.89 % |
| Tighter than box | −0.20 | 27.78 % | 25.56 % | 2.6932 | 0.1693 | 0.6476 | 66.11 % |
| Tighter than box | −0.10 | 22.78 % | 25.56 % | 2.6751 | 0.1674 | 0.6765 | 70.56 % |
| Box only | 0.00 | 23.33 % | 23.89 % | 2.4139 | 0.1722 | 0.7182 | 76.67 % |
| Extra context | +0.10 | 28.89 % | 30.56 % | 2.0991 | 0.2417 | 0.7856 | 79.44 % |
| Extra context | +0.20 | 38.33 % | 38.89 % | 1.8311 | 0.3185 | 0.8355 | 82.78 % |
| Default | +0.25 | 42.78 % | **42.22 %** | 1.7472 | 0.3637 | **0.8616** | 86.67 % |
| Extra context | +0.30 | **43.89 %** | 41.67 % | 1.7566 | **0.3763** | 0.8507 | 84.44 % |
| Extra context | +0.40 | **43.89 %** | 39.44 % | 1.7383 | 0.3427 | 0.8569 | **87.78 %** |
| Extra context | +0.60 | 39.44 % | 41.11 % | 1.7437 | 0.3686 | 0.8484 | 86.11 % |

![MTCNN crop margin vs validation/test accuracy](../outputs/phase5/margin_experiment/margin_sweep.png)

* **Making the crops as tight as the Public Figures framing does not help — it hurts badly.**
  Negative margins and the box-only crop collapse from **42.22 %** to **23.89–25.56 %** test
  accuracy (macro-F1 0.167–0.172, macro-AUC 0.648–0.718); even margin 0.00 is worse than the
  uncropped original (33.33 %). The example grid shows why: cropping inside the MTCNN box cuts off
  the mouth, chin, forehead and ears, so the face content itself is destroyed rather than just
  background being removed. Matching the *numeric* box-coverage of Public Figures therefore does
  not transfer the useful information.
* **A moderate positive margin is best and the optimum is a broad plateau, not a single point.**
  Validation accuracy peaks at +0.30/+0.40 (43.89 %) and test accuracy at +0.25 (42.22 %), but
  +0.20 to +0.60 all stay in the 39–42 % test range; the default +0.25 is therefore a reasonable
  choice (selected only by validation/visual inspection, not tuned on the test set). The
  validation and test curves peak in the same region, so this is not a test-set fluke. A small
  amount of hair/context around the face helps the frozen features; removing it entirely does
  not.
* **What this says about the domain gap.** The earlier idea that Phase 5 needed MTCNN because the
  source had lots of background/hair is incorrect: the source Public Figures images are already
  tighter than MTCNN's face box. MTCNN's **+8.89 pp** gain on original Celebrity Faces comes from
  **centring and scale-normalising** the face and trimming excess border clutter, not from
  recreating an extreme tightness. The remaining gap is a feature/identity-domain gap (the source
  backbone was trained to identify 50 seen people from tightly framed portraits, not generic
  face identity), which is better attacked by **fine-tuning the last convolutional block** on
  Celebrity Faces than by cropping even tighter. Applying MTCNN before Phase 1/2 would have
  changed almost nothing for Public Figures (90.8 % of detected boxes already cover the whole
  frame); a useful future version would instead standardise framing/alignment consistently in
  both domains and retrain the source with that pipeline.
* **Caveats.** With 180 validation and 180 test images, one image is 0.56 pp and differences of
  1–3 images between adjacent margins are noise; the sweep is a single seed and single frozen
  head. The conclusion to rely on is the large, consistent gap between destructive over-tight
  crops and moderate-context crops, plus the validation/test agreement on the broad +0.25–+0.40
  plateau.

---

# Bonus — partial fine-tuning of the transferred model

Phase 5 follows the assignment literally: the Phase 3 backbone stays **frozen** and only a new
11-class head is trained (linear probing), which gives 33.33 % on the original Celebrity Faces test
set and 42.22 % on the MTCNN-processed images. Question F concluded that the remaining error is a
*feature/identity-domain gap*, so the natural next step is to let the highest-level features adapt.
This bonus experiment does exactly that and measures how much it helps.

## Method

`src/finetune.py` (run after Phase 5, `python -m src.finetune`) starts from the same saved Phase 3
checkpoint and the same Celebrity Faces split (seed 429, 840 / 180 / 180) as Phase 5, so every row of
the comparison is directly comparable. The differences from Phase 5 are:

* **Unfreezing**: everything is frozen first (exactly as in Phase 5), then the **last conv
  block(s)** of the backbone are unfrozen, so only the highest-level identity features are adapted
  while the generic edge/texture layers stay fixed.
* **Discriminative learning rates**: the unfrozen conv layers use `lr = 1e-4` while the new head
  uses `lr = 1e-3`. A single LR would either destroy the pretrained filters (too high for the conv
  layers) or under-train the new head (too low for a freshly initialised layer).
* **Regularisation against the small training set** (840 images): weight decay `1e-4`, head dropout
  `0.3`, the Phase 3 training augmentation (horizontal flip, ±8° rotation, colour jitter) and early
  stopping on `val_acc` (`min_delta = 0.003`, `patience = 10`, at most 60 epochs, best validation
  checkpoint restored, selection on validation only).
* **A small sweep over how much to unfreeze**, because *"how much fine-tuning is worth it?"* is the
  obvious follow-up question:

  | Variant | Trainable parameters | What is trained |
  |---|---|---|
  | `ft_last1` | ≈ 298 k | last conv block (128 → 256) + new 11-class head |
  | `ft_last2` | ≈ 520 k | last two conv blocks (64 → 128, 128 → 256) + new 11-class head |

* **Evaluation**: every variant is evaluated on both the **original** and the **MTCNN-processed**
  test sets with the identical split, and compared with the saved frozen-backbone Phase 5 result
  (`outputs/phase5/finetune/comparison.csv`, `comparison.png`).

## Results

<!-- Paste the rows of outputs/phase5/finetune/comparison.md here after the Colab run -->

| Variant | Test set | Test loss | Accuracy | Macro F1 | Macro AUC | Top-5 |
|---|---|---:|---:|---:|---:|---:|
| Frozen backbone (Phase 5) | original | 1.8872 | 33.33 % | 0.3003 | 0.8017 | 83.89 % |
| Frozen backbone (Phase 5) | MTCNN | 1.7511 | 42.22 % | 0.3643 | 0.8613 | 86.11 % |
| `ft_last1` | original | TODO | TODO | TODO | TODO | TODO |
| `ft_last1` | MTCNN | TODO | TODO | TODO | TODO | TODO |
| `ft_last2` | original | TODO | TODO | TODO | TODO | TODO |
| `ft_last2` | MTCNN | TODO | TODO | TODO | TODO | TODO |

![Frozen-backbone transfer vs partial fine-tuning](../outputs/phase5/finetune/comparison.png)

## What to look for in the results

* **The size of the gain versus the frozen probe.** Fine-tuning one block should raise test
  accuracy far above the 42.22 % linear-probe ceiling — this is the single largest improvement
  available in Phase 5, and it isolates *identity features* as the bottleneck rather than face
  localisation (Question F already ruled out framing).
* **Where the accuracy comes from.** Watch the classes that collapsed under the frozen probe
  (Brad Pitt and Sandra Bullock at F1 0.000, Jennifer Lawrence 0.222 in the MTCNN evaluation): if
  they recover, the unfrozen block learned the identity cues that the frozen features lacked, rather
  than just amplifying the dominant Scarlett Johansson attractor.
* **`ft_last1` vs `ft_last2`.** More unfrozen capacity can overfit 840 images; the variant with the
  better *validation* curve is the one to report, and a validation–test gap that grows with capacity
  is itself evidence about the size of the target dataset.
* **Original vs MTCNN with fine-tuning.** The frozen model gained +8.89 pp from face cropping. If
  fine-tuning closes most of that gap, it means the frozen features were the reason cropping helped
  (the network could not ignore the background itself), which is a stronger conclusion than Phase 5
  alone could support.

## Caveats

The fine-tuning runs are a single seed with 180 test images (one image = 0.56 pp), selected on
validation accuracy only, so small differences between variants are noise; the conclusions to rely
on are the large frozen-vs-fine-tuned gap and the direction (not the exact size) of the
original-vs-MTCNN effect.

---

# Bonus — "Celebrity Twin" (playful demo on top of Phase 5)

## Motivation and what it adds

After Phase 5 the project already owns everything needed for a small creative feature: an MTCNN
pipeline that finds and crops the main face in *any* photo, and a fine-tuned 11-class transfer
model. **"Celebrity Twin"** packages the two into a demo: the user uploads any photo (their own, a
friend's, a webcam snapshot) and the system answers *"which of the 11 celebrities do you resemble
most?"* — not with a single `argmax` label but with the **full softmax probability vector** over
the 11 identities, presented as a ranked list. The feature trains nothing new
(`src/celebrity_twin.py`); it reuses `outputs/phase5/transfer_model.pt` and the exact Phase 5
detection parameters (`thresholds=[0.6, 0.7, 0.7]`, largest box, 25 % margin), so a user photo goes
through precisely the preprocessing the model was evaluated with.

## How the pipeline works

1. **Input** — any image (file, webcam frame in the app, notebook path).
2. **Face detection** — MTCNN locates faces; the main one is chosen by largest box area (ties
   broken by detector probability), cropped with the 25 % margin and resized to 224 × 224 — the
   identical transform of the MTCNN-processed dataset. If no face is found, the resized original is
   used and the user is told (the same fallback Phase 5 used for 1 of 1,200 images).
3. **Inference** — the crop goes through the frozen Phase 3 backbone + trained head and
   `torch.softmax` turns the logits into a probability per celebrity.
4. **Presentation** — the top-3 is shown as a ranked bar chart (`gr.Label` in the app,
   `twins_rankings.png` in the artifacts), plus a **side-by-side card** of the detected face and
   the celebrity reference photo.

A **verdict caption** is generated from the confidence of the top-1 score:

| Top-1 probability | Caption |
|---|---|
| > 70 % | "Uncanny resemblance to X!" |
| 40–70 % | "Strong X vibes, with a hint of Y." |
| < 40 % | "You're a unique blend — no strong match, but closest to X." |

And each result is rendered as a shareable **"Twin Certificate"**: a 1200 × 760 card (drawn with
Pillow, no browser needed) with the user's cropped face and the celebrity reference photo in gold
circles, the match percentage, the confidence band, the caption and a runner-up line
(`certificates/*.png`, grid in `certificates.png`). An interactive **Gradio app**
(`python -m src.celebrity_twin --app`, optionally `--share` for a public link) wraps the same
function: upload/webcam photo → verdict + top-3 probability bars + comparison card + certificate.
`gradio` is an optional dependency imported lazily, like `facenet-pytorch`.

## Demo results (`outputs/phase5/celebrity_twin/`)

Because no external user photos are available at report time, the demo uses **Public Figures test
images** — real faces of people outside the 11 classes, the closest available stand-in for "a user
uploads their own photo" — plus two held-out Celebrity Faces test images as a sanity check. Eight
example outputs (seed 429, `twins_predictions.csv`):

| Photo | Type | True identity | Top match | Match | Runner-up |
|---|---|---|---|---:|---|
| `264.jpg` | unseen identity | Miley Cyrus | Scarlett Johansson | 28.0 % | Angelina Jolie (24.2 %) |
| `59_copy4_index177.jpg` | unseen identity | Renee Zellweger | Scarlett Johansson | 34.2 % | Megan Fox (25.3 %) |
| `92_copy5_index342.jpg` | unseen identity | Kate Winslet | Scarlett Johansson | 42.1 % | Natalie Portman (38.6 %) |
| `8.jpg` | unseen identity | Colin Farrell | Tom Hanks | 28.2 % | Sandra Bullock (20.1 %) |
| `0.jpg` | unseen identity | Nicole Kidman | Natalie Portman | 36.5 % | Scarlett Johansson (30.4 %) |
| `74.jpg` | unseen identity | Cristiano Ronaldo | Natalie Portman | 60.6 % | Scarlett Johansson (12.5 %) |
| `051_2505e244.jpg` | held-out celebrity test | Johnny Depp | Scarlett Johansson | 20.1 % | Robert Downey Jr (11.3 %) |
| `038_254f6d4c.jpg` | held-out celebrity test | Sandra Bullock | Angelina Jolie | 33.3 % | Natalie Portman (22.7 %) |

![Celebrity Twin demo pipeline: input photos and their MTCNN crops](../outputs/phase5/celebrity_twin/twins_pipeline.png)

![Celebrity Twin top-3 match breakdown per demo photo](../outputs/phase5/celebrity_twin/twins_rankings.png)

![Celebrity Twin shareable certificates](../outputs/phase5/celebrity_twin/certificates.png)

## Honest consistency check — is the top match ever the right person?

The fun output must not hide the model's real behaviour, so the *exact upload pipeline* was re-run
on the whole Celebrity Faces test split (180 images, `twins_consistency.csv` /
`twins_test_predictions.csv`):

* the top-1 "twin" equals the true identity for **76 / 180 images (42.22 %)** — identical to the
  Phase 5 processed test accuracy (as it must be: same images, same crops, same model, `argmax` of
  the same softmax), against a 9.09 % chance level;
* the mean top-1 confidence is only **32.33 %** with a mean top1–top2 margin of **12.74 pp** —
  i.e. the typical verdict lands in the "unique blend" band, which is why the caption thresholds
  were calibrated the way they were;
* per class, the twin is reliable for Scarlett Johansson (80.0 %), Denzel Washington and Tom Hanks
  (73.3 %) and Natalie Portman (60.0 %), but Brad Pitt and Sandra Bullock are **never** the top
  match (F1 ≈ 0 in Phase 5 as well) — they get absorbed by the Scarlett Johansson / Natalie
  Portman attractors documented in Phase 5.

## Limitations (worth stating even for a fun feature)

* **Closed set.** The "closest match" is only ever relative to the same 11 identities the head was
  trained on — this is a ranking within a tiny fixed set, not a general face-similarity system. An
  uploaded face that resembles nobody in the dataset still gets a forced 100 %-summing ranking.
* **The base model is weak.** The transfer model is only ~42 % accurate on those 11 people, so a
  "31 % match" for a Brad Pitt photo (see the certificate example) is the model honestly saying it
  is unsure; the confidence bands make that visible instead of hiding it behind a bare label.
* **Preprocessing sensitivity.** Lighting, pose, image quality, multiple faces and occlusions
  change MTCNN's crop (or trigger the no-face fallback), and the prediction follows the crop.
* **Not a similarity measure.** The percentages are class probabilities of a 11-way classifier, not
  metric embeddings (e.g. FaceNet distances); they should be read as a lighthearted demo output,
  which the certificate footer states explicitly.

---

# Discussion — comparison with ImageNet ILSVRC (2012–2014)

The lecture slide *RESULTS* reports the ILSVRC image-classification results for 2012–2014. The task
is to classify a natural image into **1,000 object classes**, using ImageNet ILSVRC (about
**1.2 million** training images, 50k validation and 100k test images). The reported metric is
**top-5 error** — the percentage of test images for which the true class is not among the model's
five highest-probability predictions — so top-5 accuracy = 100 % − top-5 error. The teams are
SuperVision (AlexNet, 2012 winner), Clarifai (2013), MSRA, VGG and GoogLeNet (2014 winner);
"ImageNet 22k" marks rows that additionally trained on the full ImageNet (~22,000 categories).

| Team | Year | Top-5 error | Top-5 accuracy |
|---|---|---:|---:|
| SuperVision (AlexNet) | 2012 | 16.4 % | 83.6 % |
| SuperVision + ImageNet 22k | 2012 | 15.3 % | 84.7 % |
| Clarifai | 2013 | 11.7 % | 88.3 % |
| Clarifai + ImageNet 22k | 2013 | 11.2 % | 88.8 % |
| MSRA | 2014 | 7.35 % | 92.65 % |
| VGG | 2014 | 7.32 % | 92.68 % |
| GoogLeNet | 2014 | 6.67 % | 93.33 % |

## Our results in the same metric

Our project is also image classification, but with 50 Public Figures identities, 14,000 train /
3,500 validation / 4,000 test images, a from-scratch CNN of ~596K parameters and no external data or
pretrained weights. The metric definitions are identical.

| | ILSVRC (2012–2014) | Phase 2 baseline | Phase 3 final (E2_no_dropout) | Phase 3 best test (E1) |
|---|---:|---:|---:|---:|
| Classes | 1,000 | 50 | 50 | 50 |
| Training images | ~1.2 million | 14,000 | 14,000 | 14,000 |
| Test images | 100,000 | 4,000 | 4,000 | 4,000 |
| Model size | millions–tens of millions | 595,026 | 596,434 | 596,434 |
| Top-1 accuracy | not in table | 84.70 % | 94.17 % | 94.62 % |
| Top-5 accuracy | 83.6–93.33 % | 94.00 % | 98.42 % | 98.60 % |
| Top-5 error | 16.4–6.67 % | 6.00 % | 1.58 % | 1.40 % |

In raw numbers, the Phase 2 baseline top-5 error (6.00 %) is already numerically between VGG
(7.32 %) and GoogLeNet (6.67 %), and the Phase 3 top-5 error (1.58 % for the selected E2 model,
1.40 % for E1) is numerically lower than GoogLeNet's 6.67 %. **This is not an apples-to-apples
comparison** and we cannot claim to beat those models:

1. **50 classes vs 1,000.** Random guessing gives 2 % top-1 / 10 % top-5 accuracy on 50 classes
   but 0.1 % / 0.5 % on 1,000, so a 50-way problem is intrinsically much easier.
2. **Dataset size.** 14,000 training and 4,000 test images vs ~1.2 million and 100,000 (about
   85× and 25× larger).
3. **Data domain.** Our images are tightly cropped face photographs of 50 identities, whereas
   ImageNet has 1,000 widely varying objects and scenes with pose/scale/occlusion/clutter variation.
4. **Model size and compute.** Our CNN is < 1M parameters; AlexNet and Clarifai are ~60M, VGG
   ~138M and GoogLeNet ~6.8M, trained for days on multi-GPU clusters.
5. **Evaluation protocol.** ILSVRC entries typically report ensembles with multi-crop/multi-scale
   test-time averaging, while ours is one model, one seed and one single-view pass. Even the same
   network loses roughly 1–2 top-5 points without these tricks.

## Techniques the ILSVRC teams had that we do not

**Architecture ideas**

| Idea | Who used it | What it does | Our version |
|---|---|---|---|
| Inception modules (parallel 1×1, 3×3, 5×5 branches + pooling) | GoogLeNet | Multi-scale features at the same layer | single 3×3 conv chain |
| 1×1 bottleneck convolutions | GoogLeNet | Cheap channel reduction before expensive convs | none |
| Auxiliary classifier heads | GoogLeNet | Extra losses on intermediate layers for gradient signal/regularisation | none |
| Very deep stacks of small 3×3 convs | VGG | Depth is the main accuracy driver | only 7 convs |
| Spatial Pyramid Pooling (SPP) / multi-scale spatial pooling | MSRA (SPP-net) | Arbitrary input size and multi-scale spatial features | fixed 1×1 global average pooling |
| LRN (Local Response Normalization) | AlexNet | Cross-channel normalisation for early convergence | we use BatchNorm instead (modern and better) |
| Deconvolution visualisation to tune architecture | Clarifai / ZFNet | Inspect learned features and adjust kernels/strides | none |
| Large FC heads (4096-dim) | AlexNet, VGG | Extra classifier capacity | GAP → Linear(256→50) |
| Residual / skip connections | not in this table (ResNet, 2015) | Makes very deep networks trainable | none |

We already share several of their good ideas — ReLU and max-pooling (AlexNet), dropout (ours is
`Dropout(0.3)` + `Dropout2d(0.3)`, theirs mostly p = 0.5 on large FC layers), global average
pooling (GoogLeNet used it to replace huge FC layers) — and we have post-2014 improvements:
BatchNorm (introduced 2015; none of the table's models used it) and Adam (they used SGD +
momentum).

**Training / optimisation ideas**

| Idea | Used by | Our status |
|---|---|---|
| Learning-rate schedule (step / polynomial / cosine decay, or drops on plateau) | AlexNet, VGG, GoogLeNet | no scheduler; constant LR. Several runs still improved late (E1 best epoch 86, E3 92, E4 90), so a schedule is a clear missing ingredient. |
| Carefully tuned SGD + momentum + weight decay | all of them | mostly Adam + fixed LR; E4 tried SGD (lr 1e-2, constant, momentum 0.9) once and trailed E1. |
| Long training on large compute (weeks, multi-GPU clusters, large batches) | all of them | ~0.8–2.5 h per run on one Colab GPU, 31–93 epochs. |
| Multi-GPU / channel-split training | AlexNet (two GTX 580s) | one GPU. |
| Ensembles of several trained models | VGG, GoogLeNet, Clarifai | one model, one seed, one selected checkpoint (ensembles typically add ~1–2 top-5 points). |
| Multi-crop / multi-scale / dense test-time evaluation (TTA) | AlexNet, VGG, GoogLeNet | single deterministic pass: resize to 224×224, normalize, forward once. |

**Data and augmentation ideas**

| Idea | Used by | Our version |
|---|---|---|
| Random resized crops, random crop position, scale and aspect jitter (the most important ImageNet augmentation) | AlexNet, VGG, GoogLeNet | only `Resize((224,224))` (squash), horizontal flip p = 0.5, ±8° rotation, mild ColorJitter; no random cropping or scale jitter |
| PCA colour augmentation ("colour casting") | AlexNet | standard ColorJitter (±0.2 brightness/contrast/saturation) |
| Multi-scale training | VGG, GoogLeNet, SPP-net | fixed 224×224 |
| Test-time crop/view averaging | all | none |
| External data (ImageNet-22k) | SuperVision and Clarifai rows | none; note GoogLeNet/VGG won without external data, so it is not the main gap |
| Very large data volume | 1.2M images, 1,000 classes | 14,000 images, 50 classes (E2 reaches 99.23 % validation by epoch 23 and then mildly overfits, so more capacity is not what our task needs) |

## What if we added convolutions and trained on ImageNet?

This is a reasoned thought experiment — no such experiment was run — but the following ladder
follows from the table and our code:

1. **As-is under the < 1M parameter limit, 1,000 classes, current recipe.** Changing the classifier
   from 50 to 1,000 classes raises the linear head from `(256+1)×50 = 12,850` to
   `(256+1)×1000 = 257,000` parameters, making the whole `ImprovedCNN` **840,584** parameters and
   leaving only ~159k under the limit. A single 256→512 3×3 convolution costs
   `(9×256+1)×512 = 1,180,160` parameters — more than the entire allowed budget — so at most a
   modest conv layer or two could be added. Capacity is the hard blocker: we would expect a top-5
   error far worse than AlexNet's 16.4 %.
2. **Lift the parameter limit and scale the plain CNN (say 10–30M parameters), keeping only our
   current methods** (BatchNorm, dropout 0.3, flip/rotate/jitter, Adam, weight decay 1e-4, constant
   LR, single model, single-view evaluation). We would plausibly land in the **AlexNet / Clarifai
   tier (~11–17 % top-5 error)** and probably not reach VGG (7.32 %) or GoogLeNet (6.67 %, ~6.8M
   parameters). BatchNorm and Adam are genuine modern advantages, but constant LR, weak crop/scale
   augmentation and no ensembling would cap us.
3. **Add the missing ideas** from the table: random resized crop + scale/aspect jitter, an LR
   schedule (step / cosine / polynomial), tuned SGD or Adam, much longer training on 1.2M images,
   multi-crop/multi-scale TTA and an ensemble of several such models. Then a deep VGG-like plain CNN
   with BatchNorm and dropout becomes plausible at roughly **7–10 % top-5 error**, i.e. competitive
   with VGG (7.32 %) and near GoogLeNet (6.67 %). To reliably beat GoogLeNet's 2014 number from
   scratch we would want post-2014 ideas not in this table: residual connections (ResNet 2015,
   3.57 % top-5 error), Inception-v2/v3 with BatchNorm, and better initialisation/optimisers.
4. **Project takeaway.** "Adding another convolution" is not what separates a 596K-parameter,
   50-class model from ImageNet winners. The real missing ingredients are **scale** (data,
   width/depth, compute), **architecture motifs** (Inception, deeper stacks, later residuals),
   **LR schedules**, **stronger crop/scale augmentation**, and **ensembling + multi-crop test-time
   averaging**. Our Phase 2 → Phase 3 improvement (84.70 % → 94.17 % top-1, 94.00 % → 98.42 %
   top-5, top-5 error 6.00 % → 1.58 %) shows the right direction — BatchNorm, regularisation,
   augmentation and longer training with early stopping — but the ImageNet table measures a
   different league of task difficulty.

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
  legacy Phase 2 snapshot trained under the older fixed-budget policy is detected and retrained
  under the unified max-100 early-stopping policy (the saved Phase 2 run was resumed under this
  policy and early-stopped at epoch 17 with best checkpoint epoch 12); with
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
  `--force-detection`, `--no-resume` and `--no-save`. `python -m src.celebrity_twin` runs the bonus
  "Celebrity Twin" demo from the saved Phase 5 model (no training; options `--phase5-dir`,
  `--output-dir`, `--device`, `--margin`, `--users`, `--celebrities`, `--consistency-limit`,
  `--no-consistency`, `--image <file>` for a single photo, `--app [--share]` for the Gradio app).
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
  `outputs/phase5/finetune/` (bonus) — `comparison.csv`, `comparison.png` and
  `comparison.md` (ready-to-paste Markdown table), `run_info.json`, `summary.txt`, and one directory
  per variant (`ft_last1/`, `ft_last2/`) with `training_history.csv`, `training_curves.png`,
  `best_model.pt`, `last_checkpoint.pt`, `finetuned_model.pt`, `architecture.txt`, plus
  `original/` and `processed/` test evaluations (`metrics.csv`, `per_class_metrics.csv`,
  `top_confusions.csv`, `confusion_matrix*.csv`/`.png`, `roc_curves.png`, `sample_predictions.png`,
  `misclassified*.png`, `test_predictions.csv`).
  `outputs/phase5/celebrity_twin/` (bonus "Celebrity Twin") — `twins_pipeline.png`,
  `twins_rankings.png`, `certificates.png` + `certificates/*.png` (one shareable card per demo
  photo), `references/*.png`, `twins_predictions.csv`, `twins_consistency.csv`,
  `twins_test_predictions.csv`, `run_info.json`, `summary.txt`, `summary.md`.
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
