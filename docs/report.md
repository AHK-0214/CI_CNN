# Phase 1–2 Report — Face Recognition with Convolutional Neural Networks

**Computational Intelligence Course Project — Ferdowsi University of Mashhad, Department of Computer Engineering**

**Team members' names and student IDs:** Amirhossein Kooshesh 4011262429

All numbers, tables and figures in this report are produced by `notebooks/project_colab.ipynb`, which
clones the project repository and runs the modules in `src/` end to end from the two datasets and the
fixed seed recorded in `src/config.py` (`SEED = 429`). Re-running the notebook regenerates every
number and figure used here. The project repository is
<https://github.com/AHK-0214/CI_CNN>.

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
| Epochs | 15 |
| Random seed | 429 (`random`, NumPy, PyTorch, CUDA) |
| Device | CUDA when available (Colab T4 GPU), otherwise CPU (`device="auto"`) |
| Data augmentation | none (identical train/eval transforms) |
| Dropout / BatchNorm | none |
| LR schedule / early stopping | none |
| Model selection | after every epoch on the validation split; best checkpoint = highest validation accuracy, ties broken by lower validation loss; best checkpoint restored before test evaluation |
| Checkpoints | `best_model.pt` (best validation epoch) and `last_checkpoint.pt` (latest epoch, supports resuming a disconnected Colab runtime when settings match) |

Training and validation loss/accuracy are recorded after every epoch in
`outputs/phase2/training_history.csv` (columns `epoch, train_loss, train_acc, val_loss, val_acc,
epoch_time_sec`), plotted in `outputs/phase2/training_curves.png`, and the best model is evaluated
on the test set.

### Training history and learning curves

![Baseline CNN — training and validation loss/accuracy curves](../outputs/phase2/training_curves.png)

> **Results to fill after the Colab run.** The numeric values below are produced by the Phase 2
> training run and saved under `outputs/phase2/`; replace each `TBD` with the corresponding value
> from `run_info.json` / `training_history.csv` / `metrics.csv`.

| Quantity | Value |
|---|---|
| Best epoch (`run_info.json → best_epoch`) | TBD |
| Best validation accuracy (`best_val_acc`) | TBD |
| Best validation loss (`best_val_loss`) | TBD |
| Training accuracy at the best epoch (`training_history.csv`) | TBD |
| Training loss at the best epoch (`training_history.csv`) | TBD |
| Final epoch (15) validation accuracy / loss | TBD |
| Total training time (`total_training_time_sec`, on T4 GPU) | TBD |

### Analysis — train/validation/test behaviour and overfitting

> **Template to complete from the actual curves** (`training_curves.png`,
> `training_history.csv`, `run_info.json`):

* **Train vs validation behaviour:** at the best epoch (TBD), training accuracy was TBD % with
  train loss TBD, while validation accuracy was TBD % with validation loss TBD; the final epoch
  reached train accuracy TBD % / train loss TBD and validation accuracy TBD % / validation loss
  TBD. *(If the training accuracy is much higher than the validation accuracy and train loss keeps
  falling while validation loss rises or plateaus after epoch TBD, this is the expected sign of
  overfitting.)*
* **Signs of overfitting:** the baseline intentionally has no regularisation or augmentation, so
  the curves should show the training loss decreasing steadily while the validation loss stops
  improving / starts increasing after the best epoch, and a widening train–validation accuracy gap.
  Report the size of this gap (TBD percentage points) and the epoch where validation loss stopped
  improving (TBD).
* **Validation vs test behaviour:** the best-validation checkpoint reached test accuracy TBD %
  (test loss TBD), compared with best validation accuracy TBD % — report whether the two are
  close (good generalisation / no selection overfitting) or whether test accuracy is noticeably
  lower.
* **Why this baseline matters:** these observations quantify how much the unregularised CNN
  overfits, giving the reference point that Phase 3 (augmentation, dropout, BatchNorm, weight
  decay, hyperparameter tuning) must improve on.

## Question C — Evaluation on the test set

The best validation checkpoint (epoch TBD) is restored and evaluated on the untouched **4,000-image
Public Figures test split** (80 images per class). Predictions are the arg-max of the softmax
probabilities.

### Overall test metrics

| Metric | Value (from `outputs/phase2/metrics.csv`) |
|---|---:|
| Test loss | TBD |
| Accuracy | TBD |
| Precision (macro) | TBD |
| Recall (macro) | TBD |
| F1-score (macro) | TBD |
| AUC — one-vs-rest (macro) | TBD |
| AUC — one-vs-rest (micro) | TBD |
| Top-5 accuracy | TBD |
| Precision (weighted) | TBD |
| Recall (weighted) | TBD |
| F1-score (weighted) | TBD |

Because the test split is perfectly balanced (80 images per class), the macro and weighted averages
are essentially the same; both are reported in `metrics.csv`. AUC is computed one-vs-rest for each
of the 50 classes and then averaged (macro), alongside the pooled micro-average AUC; top-5 accuracy
checks whether the true identity is among the five highest-probability classes. Per-class
precision, recall, F1-score, support and AUC are saved in `outputs/phase2/per_class_metrics.csv`;
the best/worst classes by F1 are TBD / TBD.

### Confusion matrix

The row-normalised confusion matrix (rows = true class, columns = predicted class; the diagonal is
per-class recall) is shown below (`outputs/phase2/confusion_matrix.png`; raw counts and
row-normalised values are also saved as `confusion_matrix.csv` and
`confusion_matrix_normalized.csv`):

![Baseline CNN — test confusion matrix (row-normalised)](../outputs/phase2/confusion_matrix.png)

The most frequent confusions are saved in `outputs/phase2/top_confusions.csv` (top 15 off-diagonal
cells):

| True class | Predicted class | Count |
|---|---|---:|
| TBD | TBD | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |

### ROC curves

One-vs-rest ROC curves for all 50 classes (faint lines) with the macro-average and micro-average
curves highlighted (`outputs/phase2/roc_curves.png`):

![Baseline CNN — test ROC curves (one-vs-rest)](../outputs/phase2/roc_curves.png)

Macro-average AUC = TBD; micro-average AUC = TBD. The classes with the lowest one-vs-rest AUC are
TBD, TBD and TBD (from `per_class_metrics.csv`).

### Sample test images with true vs predicted labels

The figure below shows 8 randomly chosen correctly classified test images and the 8 most confident
misclassifications (or fewer if there are fewer errors). Each title shows the true label, the
predicted label and the prediction confidence; **green** titles are correct predictions and
**red** titles are misclassifications (`outputs/phase2/sample_predictions.png`):

![Baseline CNN — sample test predictions](../outputs/phase2/sample_predictions.png)

The 12 most confident misclassifications are also shown separately in
`outputs/phase2/misclassified.png`:

![Baseline CNN — most confident misclassifications](../outputs/phase2/misclassified.png)

All 4,000 per-sample predictions (image path, true label, predicted label, confidence, correct
flag) are saved in `outputs/phase2/test_predictions.csv`.

### Analysis — evaluation behaviour and most confused classes

> **Template to complete from the actual outputs:**

* **Overall behaviour:** the baseline reaches **TBD %** test accuracy (macro F1 = TBD, macro AUC =
  TBD, top-5 accuracy = TBD %). Compared with the best validation accuracy (TBD %) this indicates
  TBD (close / some drop). With 50 balanced classes, chance accuracy is 2 %, so the baseline
  clearly learns identity-discriminative features even without regularisation.
* **Most confused classes:** the largest off-diagonal confusion-matrix cells are TBD → TBD (TBD
  images) and TBD → TBD (TBD images); the classes with the lowest recall are TBD (TBD %) and TBD
  (TBD %). Likely causes to discuss are visual similarity between certain identities (shared
  hairstyle, facial hair, age/gender presentation — see the Phase 1 observations), large
  intra-class variation in pose/lighting/expression, and the small resolution of some faces; note
  any pair that looks surprising.
* **Precision / recall / F1 trade-off:** classes with low precision but high recall (or vice versa)
  in `per_class_metrics.csv` — e.g. TBD — show which identities are confused asymmetrically; the
  macro vs weighted metrics are essentially equal because the test set is balanced.
* **ROC-AUC:** macro AUC (TBD) vs accuracy (TBD %): AUC measures the quality of the probability
  ranking across all thresholds and is usually higher than accuracy for a 50-class softmax model;
  the lowest-AUC classes (TBD) are the ones whose probability scores are least separable.
* **Connection to Phase 3:** the overfitting gap and error patterns above motivate the Phase 3
  improvements (data augmentation, dropout / BatchNorm / weight decay, learning-rate tuning, and
  stronger architectures).

---

# Reproducibility

* **Repository:** <https://github.com/AHK-0214/CI_CNN>
* **Notebook:** `notebooks/project_colab.ipynb` clones the repo, installs `requirements.txt`,
  unzips `data.zip` (expected in `MyDrive/Colab Notebooks/CI_CNN/data.zip` for Google Drive mode,
  or uploaded interactively in upload mode), runs `src.phase1.run_phase1` and
  `src.phase2.run_phase2`, displays the tables/figures, and downloads `phase_outputs.zip`
  containing `outputs/phase1` and `outputs/phase2`.
* **Command line:** `python -m src.phase1` and `python -m src.phase2` (the latter needs PyTorch and
  is intended for a GPU runtime; re-running resumes from `outputs/phase2/last_checkpoint.pt` when
  the hyperparameters match, and `--no-resume` starts from scratch).
* **Seed:** `SEED = 429` in `src/config.py` is used for every split, model initialisation and
  training run.
* **Phase 1 outputs:** `outputs/phase1/` — count tables, split summaries, split index CSVs, count
  chart and sample-image grids.
* **Phase 2 outputs:** `outputs/phase2/` — `architecture.txt`, `training_history.csv`,
  `training_curves.png`, `metrics.csv`, `per_class_metrics.csv`, `top_confusions.csv`,
  `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion_matrix.png`,
  `roc_curves.png`, `sample_predictions.png`, `misclassified.png`, `test_predictions.csv`,
  `run_info.json`, `best_model.pt`, `last_checkpoint.pt`.
