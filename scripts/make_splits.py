"""Create fixed-seed train/val/test split files for Kvasir-SEG.

Usage (from the project root):
    python scripts/make_splits.py
"""

import random
import sys
from pathlib import Path

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import IMAGES_DIR, MASKS_DIR, SEED, SPLITS_DIR, TRAIN_RATIO, VAL_RATIO


def main() -> None:
    image_ids = {p.stem for p in IMAGES_DIR.glob("*.jpg")}
    mask_ids = {p.stem for p in MASKS_DIR.glob("*.jpg")}
    if image_ids != mask_ids:
        raise ValueError(
            f"Image/mask names do not match: "
            f"{len(image_ids - mask_ids)} images without a mask, "
            f"{len(mask_ids - image_ids)} masks without an image"
        )

    # Sort first: glob order depends on the OS, so without sorting
    # the same seed could give a different split on another machine.
    ids = sorted(image_ids)
    random.Random(SEED).shuffle(ids)

    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    splits = {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, split_ids in splits.items():
        (SPLITS_DIR / f"{name}.txt").write_text("\n".join(split_ids) + "\n")
        print(f"{name}: {len(split_ids)}")


if __name__ == "__main__":
    main()
