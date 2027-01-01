"""
Global project settings for the Face Recognition CNN project.

Keep every tunable constant here so the whole project stays consistent (the same
idea as ``src/config.py`` in the CI_Clustering project).
"""

# ---- Seed -----------------------------------------------------------------
# Base seed reused everywhere for reproducible splits / training runs.
SEED = 429

# ---- Paths ----------------------------------------------------------------
DATA_DIR            = "data"
PUBLIC_FIGURES_DIR  = f"{DATA_DIR}/Public Figures"
CELEBRITY_FACES_DIR = f"{DATA_DIR}/Celebrity Faces"
OUTPUT_DIR          = "outputs/phase1"
PHASE2_OUTPUT_DIR   = "outputs/phase2"

# ---- Splitting ratios -----------------------------------------------------
PF_VAL_RATIO   = 0.20      # 20% of the Public Figures train folder -> validation
CF_TRAIN_RATIO = 0.70      # Celebrity Faces split
CF_VAL_RATIO   = 0.15
CF_TEST_RATIO  = 0.15

# ---- Image / DataLoader settings ------------------------------------------
IMG_SIZE    = 224
BATCH_SIZE  = 32
NUM_WORKERS = 0            # 0 is the safest value on Windows and on Colab

# ---- Phase 2: baseline CNN (from scratch, < 1M trainable parameters) ------
PHASE2_NUM_CLASSES  = 50           # Public Figures identities
PHASE2_MAX_PARAMS   = 1_000_000    # hard assignment limit for trainable parameters
# Phase 2 uses the same max-epoch budget and early-stopping policy as Phase 3
# (see PHASE2_EARLY_STOPPING below, defined once the Phase 3 policy exists) so
# the baseline vs improved comparison is trained under an identical rule.
PHASE2_MAX_EPOCHS   = 100          # same maximum as PHASE3_MAX_EPOCHS
PHASE2_EPOCHS       = PHASE2_MAX_EPOCHS  # backwards-compatible name (max epochs)
PHASE2_BATCH_SIZE   = BATCH_SIZE
PHASE2_OPTIMIZER    = "adam"       # "adam" or "sgd" (with momentum 0.9)
PHASE2_LR           = 1e-3
PHASE2_WEIGHT_DECAY = 0.0          # no regularisation in the Phase 2 baseline
PHASE2_DEVICE       = "auto"       # "auto" -> CUDA when available, otherwise CPU

# ---- Phase 3: improved CNN + hyperparameter tuning ------------------------
PHASE3_OUTPUT_DIR   = "outputs/phase3"
PHASE3_MAX_PARAMS   = 1_000_000    # keep the improved model under the same limit
PHASE3_SGD_MOMENTUM = 0.9
PHASE3_DEVICE       = "auto"

# Base configurations of the Phase 3 hyperparameter tuning.  E1 is the
# reference improved configuration (BatchNorm + Dropout 0.3 + augmentation +
# weight decay 1e-4, Adam 1e-3, batch 32); E2-E6 vary one factor at a time
# around E1:
#   E2: no dropout (ablation of dropout)
#   E3: lower learning rate (3e-4)
#   E4: SGD with momentum instead of Adam
#   E5: larger batch size (64)
#   E6: no data augmentation (ablation of augmentation)
# Every experiment is selected by its best validation accuracy (ties broken by
# lower validation loss).  The same model class (ImprovedCNN) is used in all.
PHASE3_EXPERIMENTS = [
    {"name": "E1_bn_drop0.3_aug_adam_1e-3", "model": "improved",
     "optimizer": "adam", "lr": 1e-3, "batch_size": 32,
     "weight_decay": 1e-4, "dropout": 0.3, "augment": True},
    {"name": "E2_no_dropout", "model": "improved",
     "optimizer": "adam", "lr": 1e-3, "batch_size": 32,
     "weight_decay": 1e-4, "dropout": 0.0, "augment": True},
    {"name": "E3_adam_lr3e-4", "model": "improved",
     "optimizer": "adam", "lr": 3e-4, "batch_size": 32,
     "weight_decay": 1e-4, "dropout": 0.3, "augment": True},
    {"name": "E4_sgd_lr1e-2", "model": "improved",
     "optimizer": "sgd", "lr": 1e-2, "batch_size": 32,
     "weight_decay": 1e-4, "dropout": 0.3, "augment": True},
    {"name": "E5_batch64", "model": "improved",
     "optimizer": "adam", "lr": 1e-3, "batch_size": 64,
     "weight_decay": 1e-4, "dropout": 0.3, "augment": True},
    {"name": "E6_no_augmentation", "model": "improved",
     "optimizer": "adam", "lr": 1e-3, "batch_size": 32,
     "weight_decay": 1e-4, "dropout": 0.3, "augment": False},
]

# ---- Phase 3 training policy: unified early stopping ----------------------
# Instead of hand-picked per-experiment epoch counts, every experiment (E1-E6)
# trains up to the same maximum number of epochs (PHASE3_MAX_EPOCHS = 100) and
# stops early when validation accuracy stops improving meaningfully.
#
# Standard early stopping (Prechelt 1998; Keras EarlyStopping / PyTorch
# Lightning EarlyStopping): every epoch is validated, training stops after
# "patience" consecutive epochs without an improvement of at least "min_delta"
# on the monitored metric, and the best checkpoint is restored.
#   monitor    = "val_acc" (maximise; ties for best checkpoint use val loss)
#   min_delta  = 0.003  (improvement must be >= 0.3 percentage point)
#   patience   = 8      (8 consecutive non-improving epochs)
#
# "Softer" than the earlier 0.0005 / 20 setting: the thresholds are calibrated
# to the saved epoch-val accuracy curves so runs stop before the 100-epoch
# maximum, near the epoch counts of the saved histories (70/15/80/80/60/60).
# Replaying the saved curves with this rule stops at about epochs
# E1 75 / E2 21 / E3 87 / E4 86 / E5 65 / E6 58 (E6 already stops at 58 inside
# its saved history).  E2 is not special-cased: it uses the same policy as the
# other five experiments.
PHASE3_MAX_EPOCHS = 100
PHASE3_EPOCHS = PHASE3_MAX_EPOCHS  # backwards-compatible name (fallback max epochs)
PHASE3_EARLY_STOPPING = {
    "monitor": "val_acc",
    "min_delta": 0.003,
    "patience": 8,
}

# The Phase 2 baseline uses the *same* early-stopping policy and max-epoch
# budget as Phase 3 so the baseline vs improved comparison is fair.
PHASE2_EARLY_STOPPING = dict(PHASE3_EARLY_STOPPING)

PHASE3_TUNING_OUTPUT_DIR = "outputs/phase3_extended"
PHASE3_EXTENDED_OUTPUT_DIR = PHASE3_TUNING_OUTPUT_DIR
PHASE3_TUNING_EXPERIMENTS = [
    {**e, "max_epochs": PHASE3_MAX_EPOCHS}
    for e in PHASE3_EXPERIMENTS
]
PHASE3_TUNING_NAMES = [e["name"] for e in PHASE3_TUNING_EXPERIMENTS]
PHASE3_TUNING_EPOCHS = {
    e["name"]: e["max_epochs"] for e in PHASE3_TUNING_EXPERIMENTS
}

# Backwards-compatible aliases (earlier versions called this the "extended"
# Phase 3 stage; existing snapshots use the "Phase 3 extended" label).
PHASE3_EXTENDED_EPOCHS = dict(PHASE3_TUNING_EPOCHS)
PHASE3_EXTENDED_NAMES = list(PHASE3_TUNING_NAMES)
PHASE3_EXTENDED_EXPERIMENTS = [dict(e) for e in PHASE3_TUNING_EXPERIMENTS]

# ---- Phase 4: model interpretation (filters, feature maps, Grad-CAM) ------
PHASE4_OUTPUT_DIR = "outputs/phase4"
PHASE4_DEVICE = "auto"
PHASE4_NUM_CORRECT = 6          # correctly classified test images to analyse
PHASE4_NUM_WRONG = 6            # most confident misclassified test images
PHASE4_NUM_OCCLUSION = 6        # subset used for occlusion sensitivity (3 + 3)
PHASE4_FILTER_MAX_SHOW = 32     # filters displayed per convolution layer
PHASE4_FEATURE_CHANNELS = 16    # feature-map channels displayed per layer
PHASE4_OCCLUSION_PATCH = 32     # occlusion patch size (pixels)
PHASE4_OCCLUSION_STRIDE = 32    # occlusion stride -> 7 x 7 grid on 224 x 224
PHASE4_GRADCAM_LAYER = "features.26"  # last block conv + ReLU (14 x 14 x 256)
                                      # (dropout>0 variant; actual index is resolved
                                      # from the loaded model in src/phase4.py)
PHASE4_FEATURE_LAYERS = (
    ("early", "features.2"),    # block 1 conv1 + ReLU (112 x 112 x 32)
    ("early", "features.5"),    # block 1 conv2 + ReLU (112 x 112 x 32)
    ("middle", "features.13"),  # block 2 conv2 + ReLU (56 x 56 x 64)
    ("middle", "features.18"),  # block 3 conv1 + ReLU (28 x 28 x 128)
    ("middle", "features.21"),  # block 3 conv2 + ReLU (28 x 28 x 128)
    ("late", "features.26"),    # block 4 conv1 + ReLU (14 x 14 x 256)
)

# ---- Phase 5: transfer learning + face detection --------------------------
PHASE5_OUTPUT_DIR = "outputs/phase5"
PHASE5_DEVICE = "auto"
PHASE5_NUM_CLASSES = 11            # Celebrity Faces identities
PHASE5_EPOCHS = 150                # max epochs for the new classifier head
PHASE5_BATCH_SIZE = 32
PHASE5_OPTIMIZER = "adam"
PHASE5_LR = 1e-3
PHASE5_WEIGHT_DECAY = 1e-5
PHASE5_HEAD_DROPOUT = 0.3          # dropout before the new 11-class classifier
PHASE5_EARLY_STOPPING = {
    "monitor": "val_acc",
    "min_delta": 0.002,
    "patience": 25,
}
# MTCNN face detection / cropping settings (assignment suggestion).
PHASE5_MTCNN_THRESHOLDS = (0.6, 0.7, 0.7)
PHASE5_MTCNN_KEEP_ALL = True
PHASE5_FACE_MARGIN = 0.25          # extra margin around the detected box
PHASE5_FACE_DIR = "data/Celebrity Faces MTCNN"
PHASE5_DETECTION_GRID = 8          # sample original/crop pairs in the figure
# Follow-up experiment: how tight should the MTCNN crop be?  Negative margins
# crop inside the detected face box (tighter, closer to the tightly cropped
# Public Figures images); larger positives add background/hair context.
PHASE5_MARGIN_SWEEP = (-0.20, -0.10, 0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.60)
PHASE5_MARGIN_DIR = "margin_experiment"
PHASE5_FRAMING_SAMPLE_PER_CLASS = 2  # PF test images per class for box-coverage stats
PHASE5_MARGIN_EXAMPLES = 4           # test images shown across margins in the figure

# ---- Bonus feature: "Celebrity Twin" (playful demo on top of Phase 5) ------
# Uploads any photo, runs the Phase 5 MTCNN pipeline + the fine-tuned 11-class
# transfer model, and returns the ranked "which celebrity do I look like"
# probabilities plus a shareable certificate.  This is a demo/packaging layer:
# it reuses the saved Phase 5 model and detector, it does not train anything.
PHASE5_TWIN_DIR = "celebrity_twin"        # outputs sub-directory
PHASE5_TWIN_TOP_K = 3                     # classes shown in the ranking
PHASE5_TWIN_HIGH_CONFIDENCE = 0.70        # > 70% top-1 -> "uncanny resemblance"
PHASE5_TWIN_MEDIUM_CONFIDENCE = 0.40      # 40-70% -> "strong vibes, hint of ..."
PHASE5_TWIN_N_USERS = 6                   # unseen "user photos" in the demo run
PHASE5_TWIN_N_CELEBRITIES = 2             # held-out celebrity test photos as a sanity check
PHASE5_TWIN_CONSISTENCY_LIMIT = None      # test images scored for the consistency table
                                          # (None = the whole test split)
PHASE5_TWIN_GRADIO_SHARE = False          # default for `python -m src.celebrity_twin --app`

# Bonus experiment: partial fine-tuning.  The assignment's frozen-backbone
# transfer trains only the new 11-class head (linear probing); here the last
# convolutional block(s) are additionally unfrozen and fine-tuned together with
# the head on Celebrity Faces, with a lower learning rate for the unfrozen conv
# layers (standard fine-tuning practice) and light augmentation to control
# overfitting on the 840 training images.  A small sweep over how much to
# unfreeze answers "how much fine-tuning is worth it?".
PHASE5_FT_DIR = "finetune"           # outputs sub-directory
PHASE5_FT_UNFREEZE_BLOCKS = 1        # default when a call does not name a variant
PHASE5_FT_VARIANTS = [
    {"name": "ft_last1", "unfreeze_blocks": 1},
    {"name": "ft_last2", "unfreeze_blocks": 2},
]
PHASE5_FT_EPOCHS = 60                # max epochs (early stopping applies too)
PHASE5_FT_BATCH_SIZE = 32
PHASE5_FT_LR = 1e-4                  # LR for the unfrozen conv layers
PHASE5_FT_HEAD_LR = 1e-3             # LR for the new classifier head
PHASE5_FT_WEIGHT_DECAY = 1e-4
PHASE5_FT_DROPOUT = 0.3
PHASE5_FT_AUGMENT = True             # light augmentation for the small train set
PHASE5_FT_EARLY_STOPPING = {
    "monitor": "val_acc",
    "min_delta": 0.003,
    "patience": 10,
}

