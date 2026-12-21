"""Project-wide constants: paths, split settings and preprocessing."""

from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "Kvasir-SEG"
IMAGES_DIR = RAW_DIR / "images"
MASKS_DIR = RAW_DIR / "masks"
SPLITS_DIR = DATA_DIR / "splits"
OUTPUTS_DIR = ROOT / "outputs"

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
# How big a step the optimizer takes on each update. 1e-4 is a common,
# safe starting point for Adam on segmentation (Adam's default 1e-3 can
# be unstable on a from-scratch U-Net).
LEARNING_RATE = 1e-4
