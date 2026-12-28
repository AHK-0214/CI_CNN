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
PHASE2_EPOCHS       = 15
PHASE2_BATCH_SIZE   = BATCH_SIZE
PHASE2_OPTIMIZER    = "adam"       # "adam" or "sgd" (with momentum 0.9)
PHASE2_LR           = 1e-3
PHASE2_WEIGHT_DECAY = 0.0          # no regularisation in the Phase 2 baseline
PHASE2_DEVICE       = "auto"       # "auto" -> CUDA when available, otherwise CPU

# ---- Phase 3: improved CNN + hyperparameter tuning ------------------------
PHASE3_OUTPUT_DIR   = "outputs/phase3"
PHASE3_MAX_PARAMS   = 1_000_000    # keep the improved model under the same limit
PHASE3_EPOCHS       = 15           # per experiment (same budget as the Phase 2 baseline)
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

# ---- Phase 3 tuning run: five configurations with per-experiment budgets --
# Phase 3 uses a single hyperparameter-tuning stage: the five configurations
# below are trained with their own epoch budgets (no short screening stage).
# E2_no_dropout is excluded (it converged early in an earlier pilot).
# Budgets: E1 70, E3 80, E4 80, E5 60, E6 60 (350 epochs total).
# Completed run (5/5): E6_no_augmentation had the best validation accuracy
# (98.66%, test 93.20%); E1 had the highest test accuracy (93.48%).
PHASE3_EXTENDED_OUTPUT_DIR = "outputs/phase3_extended"
PHASE3_TUNING_EPOCHS = {
    "E1_bn_drop0.3_aug_adam_1e-3": 70,
    "E3_adam_lr3e-4": 80,
    "E4_sgd_lr1e-2": 80,
    "E5_batch64": 60,
    "E6_no_augmentation": 60,
}
PHASE3_TUNING_NAMES = list(PHASE3_TUNING_EPOCHS)
PHASE3_TUNING_OUTPUT_DIR = "outputs/phase3_extended"
PHASE3_TUNING_EXPERIMENTS = [
    {**e, "epochs": PHASE3_TUNING_EPOCHS[e["name"]]}
    for e in PHASE3_EXPERIMENTS if e["name"] in PHASE3_TUNING_EPOCHS
]

# Backwards-compatible aliases (earlier versions called this the "extended"
# Phase 3 stage; existing snapshots use the "Phase 3 extended" label).
PHASE3_EXTENDED_EPOCHS = dict(PHASE3_TUNING_EPOCHS)
PHASE3_EXTENDED_NAMES = list(PHASE3_EXTENDED_EPOCHS)
PHASE3_EXTENDED_EXPERIMENTS = [dict(e) for e in PHASE3_TUNING_EXPERIMENTS]
