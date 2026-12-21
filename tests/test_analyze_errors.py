"""Tests for the per-image scores of the error analysis."""

import pytest
import torch

from analyze_errors import score_image


def test_scores_of_a_hand_computed_example():
    # Predicted 3 pixels, true 4 pixels, overlap 2, image of 8 pixels.
    pred = torch.tensor([[[1.0, 1, 1, 0], [0, 0, 0, 0]]])
    mask = torch.tensor([[[0.0, 1, 1, 0], [0, 1, 1, 0]]])
    scores = score_image(pred, mask)
    assert scores["dice"] == pytest.approx(4 / 7)
    assert scores["iou"] == pytest.approx(2 / 5)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 4)
    assert scores["true_pct"] == pytest.approx(50.0)
    assert scores["pred_pct"] == pytest.approx(37.5)


def test_nothing_predicted_is_a_miss_not_a_false_alarm():
    scores = score_image(torch.zeros(1, 2, 4), torch.ones(1, 2, 4))
    assert scores["dice"] == 0.0
    assert scores["recall"] == 0.0
    assert scores["precision"] == 1.0
