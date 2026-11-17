"""Segmentation metrics: Dice and IoU, computed per image and averaged over the batch."""

import torch


def _areas(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-image pixel counts: |P ∩ G|, |P| and |G|, each of shape (B,)."""
    if pred.shape != target.shape:
        # Without this check, (B, H, W) vs (B, 1, H, W) would broadcast
        # silently and give a wrong score instead of an error.
        raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")

    pred = pred.float()
    target = target.float()

    # Sum over every axis except the batch axis (0) -> one number per image.
    dims = tuple(range(1, pred.ndim))
    intersection = (pred * target).sum(dim=dims)  # 1 only where both are 1
    pred_area = pred.sum(dim=dims)
    target_area = target.sum(dim=dims)
    return intersection, pred_area, target_area


def dice_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Dice score over the batch.

    Args:
        pred:   binary tensor of shape (B, 1, H, W), values in {0, 1}.
        target: binary tensor of shape (B, 1, H, W), values in {0, 1}.

    Returns:
        Scalar tensor: Dice computed per image, then averaged.
        An image where both pred and target are empty scores 1.0.
    """
    intersection, pred_area, target_area = _areas(pred, target)
    denominator = pred_area + target_area
    # denominator == 0 means both masks are empty: a perfect prediction.
    dice = torch.where(
        denominator > 0,
        2 * intersection / denominator,
        torch.ones_like(denominator),
    )
    return dice.mean()


def iou_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean IoU (Jaccard index) over the batch.

    Args:
        pred:   binary tensor of shape (B, 1, H, W), values in {0, 1}.
        target: binary tensor of shape (B, 1, H, W), values in {0, 1}.

    Returns:
        Scalar tensor: IoU computed per image, then averaged.
        An image where both pred and target are empty scores 1.0.
    """
    intersection, pred_area, target_area = _areas(pred, target)
    union = pred_area + target_area - intersection
    # union == 0 means both masks are empty: a perfect prediction.
    iou = torch.where(
        union > 0,
        intersection / union,
        torch.ones_like(union),
    )
    return iou.mean()


if __name__ == "__main__":
    # Smoke test: python src/metrics.py
    # 1 image, 1 channel, 2x4 pixels. Pred: 3 pixels, target: 4 pixels, overlap: 2.
    pred = torch.tensor([[[[1, 1, 1, 0],
                           [0, 0, 0, 0]]]])
    target = torch.tensor([[[[0, 1, 1, 0],
                             [0, 1, 1, 0]]]])
    print("example     dice =", round(dice_score(pred, target).item(), 4), "(expected 4/7 = 0.5714)")
    print("example     iou  =", round(iou_score(pred, target).item(), 4), "(expected 2/5 = 0.4)")

    empty = torch.zeros(1, 1, 2, 4)
    print("both empty  dice =", dice_score(empty, empty).item(), "(expected 1.0)")
    print("pred empty  dice =", dice_score(empty, target).item(), "(expected 0.0)")

    # Batch of 2: the example above + a perfect match -> mean of 0.5714 and 1.0
    batch_pred = torch.cat([pred, target])
    batch_target = torch.cat([target, target])
    print("batch of 2  dice =", round(dice_score(batch_pred, batch_target).item(), 4),
          "(expected (0.5714 + 1.0) / 2 = 0.7857)")
