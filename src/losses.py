"""Training losses: soft Dice, and BCE + Dice combined.

All losses take raw model output (logits, any real number) and a binary
target mask of the same shape (B, 1, H, W) with values in {0, 1}.
"""

import torch
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice loss: 1 - Dice, computed on probabilities instead of a 0/1 mask.

    The Dice metric thresholds predictions, and a threshold has zero gradient
    almost everywhere, so the model could not learn from it. Using sigmoid
    probabilities keeps everything smooth and differentiable.

    Args:
        logits: raw model output of shape (B, 1, H, W).
        target: binary mask of shape (B, 1, H, W), values in {0, 1}.
        smooth: added to numerator and denominator. Avoids 0/0 when both
            masks are empty (then Dice = 1, loss = 0) and softens the loss
            on tiny polyps.

    Returns:
        Scalar tensor: 1 - Dice per image, averaged over the batch. In [0, 1].
    """
    if logits.shape != target.shape:
        # Same reason as in metrics.py: catch silent broadcasting.
        raise ValueError(f"Shape mismatch: logits {tuple(logits.shape)} vs target {tuple(target.shape)}")

    probs = torch.sigmoid(logits)
    target = target.float()

    # Sum over every axis except the batch axis -> one number per image.
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    denominator = probs.sum(dim=dims) + target.sum(dim=dims)

    dice = (2 * intersection + smooth) / (denominator + smooth)
    return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """BCE + soft Dice, the usual loss for binary segmentation.

    - BCE judges every pixel on its own: stable gradients from the start.
    - Dice judges the overlap of the whole polyp: insensitive to how much
      background there is (most pixels are background, so BCE alone can
      score well by predicting "background" too often).
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        # Applies sigmoid internally in a numerically stable way,
        # which is why the model returns logits.
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice = soft_dice_loss(logits, target)  # also checks the shapes
        bce = self.bce(logits, target.float())
        return self.bce_weight * bce + self.dice_weight * dice


if __name__ == "__main__":
    # Smoke test: python src/losses.py
    # 1 image, 2x2 pixels, polyp in the top row.
    target = torch.tensor([[[[1.0, 1.0],
                             [0.0, 0.0]]]])

    # Logits 0 -> sigmoid 0.5 everywhere: the model is "unsure" about every pixel.
    unsure = torch.zeros_like(target)
    # intersection = 0.5 + 0.5 = 1, sum(probs) = 2, sum(target) = 2
    # dice = (2*1 + 1) / (2 + 2 + 1) = 3/5 -> loss = 0.4
    print("unsure     dice loss =", round(soft_dice_loss(unsure, target).item(), 4), "(expected 0.4)")
    # BCE of p = 0.5 is -ln(0.5) = ln 2 for every pixel.
    print("unsure     bce       =", round(nn.BCEWithLogitsLoss()(unsure, target).item(), 4),
          "(expected ln 2 = 0.6931)")
    print("unsure     bce+dice  =", round(BCEDiceLoss()(unsure, target).item(), 4),
          "(expected 0.6931 + 0.4 = 1.0931)")

    # Large logits with the right sign -> probabilities ~1 on the polyp, ~0 elsewhere.
    confident_right = (target * 2 - 1) * 20  # +20 on polyp, -20 on background
    print("right      bce+dice  =", round(BCEDiceLoss()(confident_right, target).item(), 4), "(expected ~0)")

    confident_wrong = -confident_right
    print("wrong      dice loss =", round(soft_dice_loss(confident_wrong, target).item(), 4),
          "(expected 1 - 1/5 = 0.8; smooth keeps it below 1)")

    # The point of a loss: gradients. Which way should each logit move?
    logits = torch.zeros_like(target, requires_grad=True)
    BCEDiceLoss()(logits, target).backward()
    print("gradient on logits:\n", logits.grad[0, 0])
    print("(negative on the polyp row -> increase those logits; positive elsewhere -> decrease)")
