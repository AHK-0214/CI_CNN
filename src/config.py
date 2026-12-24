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

# Hyperparameter-tuning grid.  E1 is the reference improved configuration
# (BatchNorm + Dropout 0.3 + augmentation + weight decay 1e-4, Adam 1e-3,
# batch 32); E2-E6 vary one factor at a time around E1:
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

# ---- Phase 3 extended: longer training for the still-improving experiments -
# In the 15-epoch tuning run, E2 (no dropout) converged around epoch 13 (best
# val acc 96.11% at epoch 13, then fell to 92.60% at epoch 15), while the other
# five experiments had their best epoch at epoch 15 with validation accuracy
# still rising and validation loss still falling.  A first extended attempt
# with 40 epochs showed that ALL five were still improving at epoch 40 (E1
# 92.51% at epoch 40, E3 84.26% at epoch 40 and rising faster, E4 50.09% at
# epoch 20 with +3.8%/epoch).  So each experiment now gets its own epoch budget
# based on its observed growth (same configurations, so checkpoints from the
# 15-epoch / 40-epoch runs can be resumed):
#   E1: 60  (near convergence by 40 - +0.2%/epoch, small extra budget)
#   E3: 80  (slower lr 3e-4 - still +0.8%/epoch at 40, needs the most after E4)
#   E4: 90  (SGD - much slower, only at 50% after 20 epochs)
#   E5: 65  (batch 64 was behind E1 at epoch 15, so a bit more than E1)
#   E6: 55  (no augmentation was ahead of E1 at epoch 15, likely converges sooner)
PHASE3_EXTENDED_OUTPUT_DIR = "outputs/phase3_extended"
PHASE3_EXTENDED_EPOCHS = {
    "E1_bn_drop0.3_aug_adam_1e-3": 60,
    "E3_adam_lr3e-4": 80,
    "E4_sgd_lr1e-2": 90,
    "E5_batch64": 65,
    "E6_no_augmentation": 55,
}
PHASE3_EXTENDED_NAMES = list(PHASE3_EXTENDED_EPOCHS)
PHASE3_EXTENDED_EXPERIMENTS = [
    {**e, "epochs": PHASE3_EXTENDED_EPOCHS[e["name"]]}
    for e in PHASE3_EXPERIMENTS if e["name"] in PHASE3_EXTENDED_EPOCHS
]
