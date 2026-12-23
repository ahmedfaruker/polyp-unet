"""Project-wide constants: paths, split, preprocessing, model and training settings."""

from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "Kvasir-SEG"
IMAGES_DIR = RAW_DIR / "images"
MASKS_DIR = RAW_DIR / "masks"
SPLITS_DIR = DATA_DIR / "splits"
OUTPUTS_DIR = ROOT / "outputs"
# Saved model weights (large binaries, ignored by git).
CHECKPOINTS_DIR = ROOT / "checkpoints"
# The run chosen as the final model; scripts/predict.py uses it by default.
FINAL_RUN = "resnet34_352"

# --- Split ---
SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1  # the remaining 10% is test

# --- Preprocessing ---
IMAGE_SIZE = 256

# Masks are JPGs, so compression leaves values between 0 and 255.
# Pixels above this value are polyp (1), the rest background (0).
MASK_THRESHOLD = 127

# --- DataLoader ---
BATCH_SIZE = 8
# Background processes that load/augment batches while the GPU trains.
# Kept low on Windows: each worker is a fresh process, slow to start.
NUM_WORKERS = 2

# ImageNet statistics: the standard choice, and required later
# if we switch to a pretrained encoder.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# --- Model ---
# Channels of the first U-Net block; every deeper level doubles it
# (64 -> 128 -> 256 -> 512 -> 1024). 64 matches the original paper (31M
# parameters). 32 has ~4x fewer (7.8M): faster, and less prone to memorizing
# the 800 training images. Worth comparing both later.
BASE_CHANNELS = 64

# --- Training ---
# How big a step the optimizer takes on each update. Adam moves every
# parameter by roughly this much per step. 1e-3 (Adam's default) was stable
# in the single-batch overfit check and ~10x faster than 1e-4; a scheduler
# will lower it once the val score stops improving.
LEARNING_RATE = 1e-3

# bf16 mixed precision: the heavy GPU operations (convolutions) run in 16-bit,
# weights, optimizer updates and the loss stay in 32-bit. Measured at batch 8:
# 2.3 GB instead of 3.95 GB, 186 ms instead of 329 ms per step. bf16 has the
# same range as fp32, so no GradScaler is needed (unlike fp16). GPU only.
USE_BF16 = True

# One epoch = one pass over the 800 train images (~22 s with bf16).
# 50 epochs is ~20 minutes. Only the best epoch by val mDice is kept,
# so training longer than needed costs time, not quality.
NUM_EPOCHS = 50

# Learning-rate scheduler (ReduceLROnPlateau): when val mDice has not
# improved for LR_PATIENCE epochs in a row, multiply the learning rate by
# LR_FACTOR (1e-3 -> 5e-4 -> 2.5e-4 ...), never going below MIN_LR.
LR_PATIENCE = 5
LR_FACTOR = 0.5
MIN_LR = 1e-6
