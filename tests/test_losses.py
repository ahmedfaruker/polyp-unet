"""Tests for the soft Dice loss and BCE + Dice.

Soft Dice with smoothing s on probabilities p = sigmoid(logits):
    loss = 1 - (2 * sum(p * g) + s) / (sum(p) + sum(g) + s)
"""

import math

import pytest
import torch
from torch import nn

from losses import BCEDiceLoss, soft_dice_loss

# A logit this large gives sigmoid ~1 (or ~0 when negative): a confident model.
BIG = 20.0


def mask(rows: list[list[float]]) -> torch.Tensor:
    """2D list -> (1, 1, H, W) tensor: a batch with one single-channel mask."""
    return torch.tensor(rows, dtype=torch.float32)[None, None]


TARGET = mask([[1, 1],
               [0, 0]])


def confident(target: torch.Tensor) -> torch.Tensor:
    """Logits that are +BIG on the polyp and -BIG on the background."""
    return (target * 2 - 1) * BIG


# --- Hand-computed values -----------------------------------------------------

def test_dice_loss_with_unsure_model():
    # p = 0.5 everywhere: intersection = 1, sum(p) = 2, sum(g) = 2
    # loss = 1 - (2*1 + 1) / (2 + 2 + 1) = 1 - 3/5 = 0.4
    logits = torch.zeros_like(TARGET)
    assert soft_dice_loss(logits, TARGET).item() == pytest.approx(0.4)


def test_bce_dice_with_unsure_model():
    # BCE at p = 0.5 is ln 2 per pixel; Dice part is 0.4 (test above).
    logits = torch.zeros_like(TARGET)
    assert BCEDiceLoss()(logits, TARGET).item() == pytest.approx(math.log(2) + 0.4)


def test_weights_scale_each_term():
    logits = torch.zeros_like(TARGET)
    loss = BCEDiceLoss(bce_weight=0.5, dice_weight=2.0)(logits, TARGET)
    assert loss.item() == pytest.approx(0.5 * math.log(2) + 2.0 * 0.4)


# --- Edge cases ---------------------------------------------------------------

def test_confident_right_is_near_zero():
    assert soft_dice_loss(confident(TARGET), TARGET).item() == pytest.approx(0.0, abs=1e-6)
    assert BCEDiceLoss()(confident(TARGET), TARGET).item() == pytest.approx(0.0, abs=1e-6)


def test_confident_wrong_is_high():
    # intersection ~0, sum(p) ~2, sum(g) = 2 -> loss = 1 - 1/5 = 0.8
    assert soft_dice_loss(-confident(TARGET), TARGET).item() == pytest.approx(0.8, abs=1e-6)


def test_both_empty_gives_zero_loss():
    # No polyp, none predicted: smoothing turns 0/0 into 1/1, not NaN.
    empty = torch.zeros(1, 1, 4, 4)
    loss = soft_dice_loss(-BIG * torch.ones_like(empty), empty)
    assert not torch.isnan(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_dice_loss_is_per_image_mean():
    # Image 1: unsure (loss 0.4). Image 2: perfect (loss ~0). Mean: 0.2.
    logits = torch.cat([torch.zeros_like(TARGET), confident(TARGET)])
    target = torch.cat([TARGET, TARGET])
    assert soft_dice_loss(logits, target).item() == pytest.approx(0.2, abs=1e-6)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Shape mismatch"):
        soft_dice_loss(torch.zeros(2, 1, 4, 4), torch.zeros(2, 4, 4))


# --- Gradients ----------------------------------------------------------------

def test_gradient_points_toward_target():
    # Gradient descent moves each logit against its gradient, so:
    # polyp pixels need a negative gradient (logit goes up),
    # background pixels a positive one (logit goes down).
    logits = torch.zeros_like(TARGET, requires_grad=True)
    BCEDiceLoss()(logits, TARGET).backward()
    grad = logits.grad[0, 0]
    assert (grad[TARGET[0, 0] == 1] < 0).all()
    assert (grad[TARGET[0, 0] == 0] > 0).all()


def test_bce_part_matches_pytorch():
    # With dice_weight = 0 only the BCE term is left.
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8)
    target = (torch.rand(2, 1, 8, 8) > 0.5).float()
    ours = BCEDiceLoss(dice_weight=0.0)(logits, target)
    reference = nn.BCEWithLogitsLoss()(logits, target)
    assert ours.item() == pytest.approx(reference.item())
