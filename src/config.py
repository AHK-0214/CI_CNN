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
