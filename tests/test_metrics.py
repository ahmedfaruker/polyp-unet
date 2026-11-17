"""Tests for Dice and IoU against hand-computed examples.

Formulas:
    Dice = 2|P ∩ G| / (|P| + |G|)
    IoU  =  |P ∩ G| / (|P| + |G| - |P ∩ G|)
"""

import pytest
import torch

from metrics import dice_score, iou_score


def mask(rows: list[list[int]]) -> torch.Tensor:
    """2D list -> (1, 1, H, W) tensor: a batch with one single-channel mask."""
    return torch.tensor(rows, dtype=torch.float32)[None, None]


# --- Hand-computed examples ---------------------------------------------------

def test_partial_overlap_2x4():
    # |P| = 3, |G| = 4, |P ∩ G| = 2
    # Dice = 2*2 / (3+4) = 4/7     IoU = 2 / (3+4-2) = 2/5
    pred = mask([[1, 1, 1, 0],
                 [0, 0, 0, 0]])
    target = mask([[0, 1, 1, 0],
                   [0, 1, 1, 0]])
    assert dice_score(pred, target).item() == pytest.approx(4 / 7)
    assert iou_score(pred, target).item() == pytest.approx(2 / 5)


def test_partial_overlap_4x4():
    # |P| = 4, |G| = 6, |P ∩ G| = 2 (column 1, rows 0-1)
    # Dice = 2*2 / (4+6) = 0.4     IoU = 2 / (4+6-2) = 0.25
    pred = mask([[1, 1, 0, 0],
                 [1, 1, 0, 0],
                 [0, 0, 0, 0],
                 [0, 0, 0, 0]])
    target = mask([[0, 1, 1, 1],
                   [0, 1, 1, 1],
                   [0, 0, 0, 0],
                   [0, 0, 0, 0]])
    assert dice_score(pred, target).item() == pytest.approx(0.4)
    assert iou_score(pred, target).item() == pytest.approx(0.25)


# --- Edge cases ---------------------------------------------------------------

def test_perfect_match_scores_one():
    target = mask([[0, 1, 1, 0],
                   [0, 1, 1, 0]])
    assert dice_score(target, target).item() == pytest.approx(1.0)
    assert iou_score(target, target).item() == pytest.approx(1.0)


def test_no_overlap_scores_zero():
    pred = mask([[1, 1, 0, 0],
                 [1, 1, 0, 0]])
    target = mask([[0, 0, 1, 1],
                   [0, 0, 1, 1]])
    assert dice_score(pred, target).item() == pytest.approx(0.0)
    assert iou_score(pred, target).item() == pytest.approx(0.0)


def test_both_empty_scores_one():
    # No polyp predicted, no polyp present: a perfect prediction, not 0/0 = NaN.
    empty = torch.zeros(1, 1, 4, 4)
    assert dice_score(empty, empty).item() == pytest.approx(1.0)
    assert iou_score(empty, empty).item() == pytest.approx(1.0)


def test_empty_pred_on_polyp_scores_zero():
    # Model missed the polyp entirely.
    pred = torch.zeros(1, 1, 2, 4)
    target = mask([[0, 1, 1, 0],
                   [0, 1, 1, 0]])
    assert dice_score(pred, target).item() == pytest.approx(0.0)
    assert iou_score(pred, target).item() == pytest.approx(0.0)


def test_pred_on_empty_target_scores_zero():
    # Model predicted a polyp where there is none.
    pred = mask([[0, 1, 1, 0],
                 [0, 1, 1, 0]])
    target = torch.zeros(1, 1, 2, 4)
    assert dice_score(pred, target).item() == pytest.approx(0.0)
    assert iou_score(pred, target).item() == pytest.approx(0.0)


# --- Batch behaviour ----------------------------------------------------------

def test_batch_is_mean_of_per_image_scores():
    # Image 1: 1-pixel polyp, completely missed  -> Dice 0
    # Image 2: 16-pixel polyp, perfectly found   -> Dice 1
    # Per-image mean = 0.5. (Pooling all pixels together would give
    # 2*16 / (16+17) ≈ 0.97 and hide the missed small polyp.)
    small_target = torch.zeros(1, 1, 4, 4)
    small_target[0, 0, 0, 0] = 1
    small_pred = torch.zeros(1, 1, 4, 4)
    large = torch.ones(1, 1, 4, 4)

    pred = torch.cat([small_pred, large])
    target = torch.cat([small_target, large])
    assert dice_score(pred, target).item() == pytest.approx(0.5)
    assert iou_score(pred, target).item() == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(5))
def test_dice_iou_relation_on_random_masks(seed):
    # For a single image: Dice = 2*IoU / (1 + IoU), and both lie in [0, 1].
    generator = torch.Generator().manual_seed(seed)
    pred = torch.randint(0, 2, (1, 1, 16, 16), generator=generator).float()
    target = torch.randint(0, 2, (1, 1, 16, 16), generator=generator).float()

    dice = dice_score(pred, target).item()
    iou = iou_score(pred, target).item()
    assert 0.0 <= iou <= dice <= 1.0
    assert dice == pytest.approx(2 * iou / (1 + iou))


# --- Input handling -----------------------------------------------------------

def test_accepts_bool_and_uint8_masks():
    pred = mask([[1, 1, 1, 0],
                 [0, 0, 0, 0]])
    target = mask([[0, 1, 1, 0],
                   [0, 1, 1, 0]])
    for dtype in (torch.bool, torch.uint8):
        assert dice_score(pred.to(dtype), target.to(dtype)).item() == pytest.approx(4 / 7)


def test_shape_mismatch_raises():
    pred = torch.zeros(2, 1, 4, 4)
    target = torch.zeros(2, 4, 4)  # missing channel axis
    with pytest.raises(ValueError, match="Shape mismatch"):
        dice_score(pred, target)
