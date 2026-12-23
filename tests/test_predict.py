"""Tests for predicting on a single image file."""

import numpy as np
import pytest
import torch
from torch import nn

from predict import predict_mask, read_image, save_image
from viz import mark_polyp


class BrightIsPolyp(nn.Module):
    """Fake model: every pixel brighter than the ImageNet mean is polyp."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1, keepdim=True)


def make_image() -> tuple[np.ndarray, np.ndarray]:
    """A black 300x400 image with a white rectangle, and where the rectangle is."""
    truth = np.zeros((300, 400), bool)
    truth[60:180, 200:360] = True
    return np.repeat(truth[:, :, None] * np.uint8(255), 3, axis=2), truth


def test_mask_has_the_size_of_the_image_and_the_right_place():
    image, truth = make_image()  # not square, and not the model's input size
    mask = predict_mask(BrightIsPolyp(), image, 64, torch.device("cpu"))
    assert mask.shape == (300, 400)
    assert mask.dtype == bool
    assert (mask == truth).mean() > 0.97


def test_marking_changes_only_the_polyp_and_its_edge():
    image, truth = make_image()
    before = image.copy()
    marked = mark_polyp(image, truth)
    assert (image == before).all()  # the input is not modified
    assert (marked[truth] != image[truth]).any(axis=1).all()
    assert (marked[250:] == image[250:]).all()  # far away: untouched
    assert (mark_polyp(image, np.zeros_like(truth)) == image).all()  # nothing found


def test_save_and_read_with_turkish_letters_in_the_path(tmp_path):
    image, _ = make_image()
    image[:, :, 0] = 200  # makes a red/blue mix-up visible
    path = tmp_path / "çığ" / "şüpheli görüntü.png"
    save_image(path, image)
    assert (read_image(path) == image).all()


def test_a_file_that_is_no_image_raises(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("hello")
    with pytest.raises(ValueError, match="Not a readable image"):
        read_image(path)
