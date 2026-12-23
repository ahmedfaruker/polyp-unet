"""PyTorch Dataset and DataLoader for Kvasir-SEG."""

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    IMAGES_DIR,
    MASK_THRESHOLD,
    MASKS_DIR,
    NUM_WORKERS,
    SPLITS_DIR,
)
from transforms import get_eval_transforms, get_train_transforms


class KvasirSegDataset(Dataset):
    """Loads (image, mask) pairs for one split: "train", "val" or "test".

    Returns:
        image: float32 tensor of shape (3, H, W), normalized.
        mask:  float32 tensor of shape (1, H, W), values in {0, 1}.
    """

    def __init__(self, split: str, transform: A.Compose) -> None:
        split_file = SPLITS_DIR / f"{split}.txt"
        self.ids = split_file.read_text().split()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.ids[idx]
        image = self._read_image(image_id)
        mask = self._read_mask(image_id)

        out = self.transform(image=image, mask=mask)
        image, mask = out["image"], out["mask"]

        # (H, W) uint8 -> (1, H, W) float: same layout as the model output
        # (one channel: polyp probability), which the loss will need.
        mask = mask.unsqueeze(0).float()
        return image, mask

    @staticmethod
    def _read_image(image_id: str) -> np.ndarray:
        path = IMAGES_DIR / f"{image_id}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        # OpenCV loads BGR; models and matplotlib expect RGB.
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _read_mask(image_id: str) -> np.ndarray:
        path = MASKS_DIR / f"{image_id}.jpg"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {path}")
        # Threshold BEFORE augmentation: geometric transforms use nearest
        # interpolation for masks, so 0/1 values stay 0/1.
        return (mask > MASK_THRESHOLD).astype(np.uint8)


def seed_worker_augmentations(worker_id: int) -> None:
    """Give each DataLoader worker its own augmentation random state.

    Albumentations keeps its own random generator, separate from torch's.
    On Windows every worker receives a copy of the dataset with that
    generator in the same state, so without this all workers would apply
    the same random flips and rotations. PyTorch gives every worker a
    different seed (derived from torch's seed, so it is reproducible);
    we hand it on to the augmentation pipeline.
    """
    dataset = get_worker_info().dataset
    while not hasattr(dataset, "transform"):  # unwrap e.g. a Subset
        dataset = dataset.dataset
    dataset.transform.set_random_seed(torch.initial_seed() % 2**32)


def get_dataloader(
    split: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    image_size: int = IMAGE_SIZE,
) -> DataLoader:
    """Build the DataLoader for a split, with the right transforms for it.

    Images and masks are resized to image_size x image_size.
    """
    is_train = split == "train"
    transform = get_train_transforms(image_size) if is_train else get_eval_transforms(image_size)
    # Without workers (num_workers=0) the main process augments: seed the
    # pipeline from torch's seed so that seeding torch makes it reproducible.
    transform.set_random_seed(torch.initial_seed() % 2**32)
    dataset = KvasirSegDataset(split, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        # Train: new random order every epoch. Val/test: fixed order.
        shuffle=is_train,
        num_workers=num_workers,
        # Faster CPU -> GPU copies; no effect without a GPU.
        pin_memory=torch.cuda.is_available(),
        # Train: skip a too-small last batch (BatchNorm breaks on 1 sample).
        drop_last=is_train,
        # Keep the worker processes alive between epochs. Otherwise they are
        # restarted every epoch, which costs ~4 s each time on Windows.
        # Only allowed with workers (num_workers=0 loads in the main process).
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker_augmentations,
    )


if __name__ == "__main__":
    # Smoke test: python src/dataset.py
    for split in ("train", "val", "test"):
        loader = get_dataloader(split)
        images, masks = next(iter(loader))
        print(f"{split:5} | {len(loader.dataset)} samples -> {len(loader)} batches")
        print(f"      images {tuple(images.shape)} {images.dtype} "
              f"min={images.min():.2f} max={images.max():.2f}")
        print(f"      masks  {tuple(masks.shape)} {masks.dtype} "
              f"values={masks.unique().tolist()}")

    # Workers must augment independently. Every item below is train image 0,
    # so items can only differ through augmentation. With 2 workers and
    # batch_size=1, worker 0 makes items 0, 2, 4 and worker 1 makes 1, 3, 5.
    from torch.utils.data import Subset

    train = get_dataloader("train")
    repeated = DataLoader(Subset(train.dataset, [0] * 6), batch_size=1, num_workers=2,
                          worker_init_fn=seed_worker_augmentations)
    items = [image for image, _ in repeated]
    same_pairs = sum(torch.equal(items[i], items[i + 1]) for i in (0, 2, 4))
    print(f"augmentation: {same_pairs}/3 item pairs identical across the 2 workers (expected 0)")

    # Same torch seed -> same augmented first batch.
    firsts = []
    for _ in range(2):
        torch.manual_seed(42)
        firsts.append(next(iter(get_dataloader("train")))[0])
    print(f"reproducible: same seed gives the same first train batch: {torch.equal(*firsts)}")
