"""Albumentations pipelines for training and evaluation."""

import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import IMAGE_SIZE, MEAN, STD


def get_train_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Resize + random geometric/color augmentation + normalize."""
    return A.Compose(
        [
            # Resize first so every later step works on a small image (faster).
            A.Resize(image_size, image_size),
            # Geometric: applied to image AND mask together.
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                p=0.5,
            ),
            # Color: applied to the image only, the mask is left untouched.
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Deterministic: resize + normalize only, no randomness."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ]
    )
