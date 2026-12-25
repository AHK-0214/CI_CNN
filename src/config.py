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
# still rising and validation loss still falling.  The latest Colab extended
# outputs showed:
#   - E1 at 60 epochs: best val acc 95.83% at epoch 59 (test acc 92.77%),
#     val loss still falling (0.2359 at epoch 49 -> 0.1791 at epoch 59) and
#     train acc only 82% (strong augmentation + dropout) -> still improving.
#   - E3 at 34 epochs: best val acc 78.94% at epoch 34, val loss 0.7772 and
#     falling fast (~+1.5%/epoch); at lr 3e-4 it needs ~1.75x as many epochs
#     as E1 to reach the same accuracy.
# Comparing each experiment's validation-accuracy milestones with E1 gives the
# epoch ratios below.  The budgets keep the same 350-epoch total while giving
# E1 10 more epochs and trimming the slowest experiments (checkpoints from the
# 15-epoch and earlier extended runs resume seamlessly, same configs):
#   E1: 70  (60 -> 70: best at epoch 59, val loss still falling, +10 epochs)
#   E3: 80  (kept: ~1.75x E1; 80 ~ E1 ep 46 ~93.5%, still shows the low-lr gap)
#   E4: 80  (90 -> 80: ~1.95x E1; 80 ~ E1 ep 41, capped for runtime)
#   E5: 60  (65 -> 60: ~1.10x E1)
#   E6: 60  (55 -> 60: ~0.95x E1; also enough to reveal any overfitting)
PHASE3_EXTENDED_OUTPUT_DIR = "outputs/phase3_extended"
PHASE3_EXTENDED_EPOCHS = {
    "E1_bn_drop0.3_aug_adam_1e-3": 70,
    "E3_adam_lr3e-4": 80,
    "E4_sgd_lr1e-2": 80,
    "E5_batch64": 60,
    "E6_no_augmentation": 60,
}
PHASE3_EXTENDED_NAMES = list(PHASE3_EXTENDED_EPOCHS)
PHASE3_EXTENDED_EXPERIMENTS = [
    {**e, "epochs": PHASE3_EXTENDED_EPOCHS[e["name"]]}
    for e in PHASE3_EXPERIMENTS if e["name"] in PHASE3_EXTENDED_EPOCHS
]
