"""Tests for the training augmentation, on a made-up image."""

import numpy as np
import torch

from transforms import get_train_transforms


def augmented_samples(n: int = 50) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Augment one image n times: a white square on black, with a matching mask."""
    mask = np.zeros((300, 400), np.uint8)
    mask[100:200, 150:250] = 1
    image = np.repeat(mask[:, :, None] * 255, 3, axis=2)
    transform = get_train_transforms(image_size=64)
    transform.set_random_seed(0)
    samples = [transform(image=image, mask=mask) for _ in range(n)]
    return [(s["image"], s["mask"]) for s in samples]


def test_shapes_and_binary_masks():
    for image, mask in augmented_samples():
        assert image.shape == (3, 64, 64)
        assert mask.shape == (64, 64)
        assert set(mask.unique().tolist()) <= {0, 1}


def test_mask_moves_together_with_the_image():
    # The square is white in the image and 1 in the mask, so after any flip,
    # rotation or zoom the bright pixels must still be the mask pixels.
    for image, mask in augmented_samples():
        middle = (image[0].max() + image[0].min()) / 2
        agreement = ((image[0] > middle) == mask.bool()).float().mean()
        assert agreement > 0.95
