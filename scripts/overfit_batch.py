"""Sanity check: can the model memorize a single batch?

Train on the same 8 images over and over. A correctly wired model, loss and
optimizer must drive the loss toward 0 and the Dice toward 1. If they do not,
there is a bug (wrong mask scale, missing zero_grad, frozen layers, ...),
and a long training run would only hide it.

Run: python scripts/overfit_batch.py
"""

import sys
import time
from pathlib import Path

import torch

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dataset import get_dataloader
from losses import BCEDiceLoss
from metrics import dice_score
from model import UNet
from training import train_step

NUM_STEPS = 300
LOG_EVERY = 25
# Fixed here, independent of config.LEARNING_RATE, so the PASS threshold
# stays valid if the training rate changes. 1e-4 is too slow for 300 steps:
# Dice reaches ~0.99 by step 50, but the background probabilities only crawl
# down to ~0.2, so the soft losses stay high for hundreds of steps.
OVERFIT_LR = 1e-3


@torch.no_grad()
def batch_stats(model: torch.nn.Module, images: torch.Tensor, masks: torch.Tensor) -> tuple[float, float]:
    """mDice of the thresholded prediction, and the mean probability on background pixels."""
    probs = torch.sigmoid(model(images))
    dice = dice_score((probs > 0.5).float(), masks).item()
    # Thresholded Dice only asks "is it below 0.5?". The losses also care
    # how far below: a background pixel at 0.3 counts as right for Dice,
    # but still adds to the soft Dice and BCE losses.
    background_prob = probs[masks == 0].mean().item()
    return dice, background_prob


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fetched once and reused: every step sees exactly the same 8 images.
    images, masks = next(iter(get_dataloader("train")))
    images, masks = images.to(device), masks.to(device)

    model = UNet().to(device)
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=OVERFIT_LR)

    print(f"device: {device} | one batch of {images.shape[0]} images | "
          f"{NUM_STEPS} steps | lr {OVERFIT_LR:.0e}")
    print(f"{'step':>5} {'loss':>8} {'dice':>7} {'bg prob':>8} {'time':>7}")

    start = time.perf_counter()
    first_loss = None
    for step in range(1, NUM_STEPS + 1):
        loss = train_step(model, images, masks, loss_fn, optimizer)
        if first_loss is None:
            first_loss = loss
        if step == 1 or step % LOG_EVERY == 0:
            dice, bg_prob = batch_stats(model, images, masks)
            print(f"{step:>5} {loss:>8.4f} {dice:>7.4f} {bg_prob:>8.3f} "
                  f"{time.perf_counter() - start:>6.1f}s")

    # The final check, in eval mode: BatchNorm now uses its running averages,
    # the way it will when the model predicts on new images.
    model.eval()
    eval_dice, _ = batch_stats(model, images, masks)
    print(f"\nloss: {first_loss:.4f} -> {loss:.4f}")
    print(f"dice (train mode): {dice:.4f}   dice (eval mode): {eval_dice:.4f}")

    ok = loss < 0.1 and dice > 0.95
    print("PASS: the model can memorize a batch" if ok
          else "FAIL: the loss did not approach 0, look for a bug")


if __name__ == "__main__":
    main()
