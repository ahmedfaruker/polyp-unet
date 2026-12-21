"""Training the U-Net: one step, one epoch, evaluation, and the full loop.

Run: python src/train.py             (NUM_EPOCHS from config.py)
     python src/train.py --epochs 3  (a quick try)
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    CHECKPOINTS_DIR,
    LEARNING_RATE,
    LR_FACTOR,
    LR_PATIENCE,
    MIN_LR,
    NUM_EPOCHS,
    OUTPUTS_DIR,
    ROOT,
    SEED,
    USE_BF16,
)
from metrics import dice_score, iou_score


def seed_everything(seed: int) -> None:
    """Seed every random number generator the training uses.

    Covers model initialization and dropout (torch, also on the GPU), the
    shuffling of the train set (torch), worker and augmentation seeds
    (derived from torch, see dataset.seed_worker_augmentations), and any
    Python or NumPy randomness. GPU kernels can still differ in the last
    digits between runs, so two runs match closely, not bit for bit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    use_bf16: bool = USE_BF16,
) -> float:
    """One optimization step on one batch. Returns the loss before the update.

    The four lines every PyTorch training loop is built on:
    forward -> loss -> backward -> step.

    use_bf16: run the forward pass in bf16 mixed precision. Only takes effect
    on a CUDA GPU; on the CPU the step always runs in fp32.
    """
    # train(): BatchNorm uses the current batch's statistics (and updates
    # its running averages). The opposite of the model.eval() used for inference.
    model.train()

    # 1. Forward: the model makes its prediction. PyTorch records every
    #    operation along the way, so it can trace the loss back later.
    #    Inside autocast, convolutions run in bf16 (half the memory, faster
    #    on the GPU); the weights themselves stay fp32.
    bf16 = use_bf16 and images.device.type == "cuda"
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(images)

    # 2. Loss: one number that says how wrong the prediction is.
    #    Computed in fp32, outside autocast: it sums over many pixels,
    #    where bf16's ~3 significant digits would lose precision.
    loss = loss_fn(logits.float(), masks)

    # 3. Backward (runs in the same precision as the forward pass):
    #    compute the gradient of the loss with respect to every
    #    parameter and store it in param.grad. Gradients add up across
    #    backward() calls, so the old ones are cleared first.
    optimizer.zero_grad()
    loss.backward()

    # 4. Step: the optimizer nudges every parameter against its gradient,
    #    so that the loss gets a little smaller.
    optimizer.step()

    # .item(): plain Python number, detached from the recorded graph.
    return loss.item()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_bf16: bool = USE_BF16,
) -> float:
    """One pass over the whole train loader. Returns the mean loss of its batches.

    The model changes after every batch, so this is the average over a moving
    target: early batches were scored by a worse model than late ones.
    """
    total_loss = 0.0
    # tqdm wraps the loader and draws a progress bar while we iterate over it.
    progress = tqdm(loader, desc="train", unit="batch", leave=False)
    for images, masks in progress:
        # non_blocking: with pin_memory=True (set in get_dataloader), the copy
        # to the GPU can overlap with work the GPU is still doing.
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        loss = train_step(model, images, masks, loss_fn, optimizer, use_bf16)
        total_loss += loss
        progress.set_postfix(loss=f"{loss:.4f}")

    # Every batch has the same size (drop_last=True for train),
    # so the mean over batches is also the mean over images.
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    use_bf16: bool = USE_BF16,
) -> dict[str, float]:
    """Score the model on a whole loader (val or test) without changing it.

    Returns {"loss", "dice", "iou"}: means over images, so that a smaller last
    batch (val: 12 x 8 + 4 images) does not count as much as a full one.
    """
    # eval(): BatchNorm uses the running averages collected during training,
    # not the statistics of this batch. Predictions then depend only on the
    # image itself, not on which other images share its batch.
    model.eval()

    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    n_images = 0
    for images, masks in tqdm(loader, desc="eval", unit="batch", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        # Same precision as in training, so val scores match how the model ran.
        bf16 = use_bf16 and images.device.type == "cuda"
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(images)
        logits = logits.float()

        # Prediction: probability > 0.5 -> polyp. Metrics need a 0/1 mask.
        preds = (torch.sigmoid(logits) > 0.5).float()

        # Each function returns the mean over this batch; multiplying by the
        # batch size turns it back into a sum, so batches are weighted by size.
        batch_size = images.shape[0]
        totals["loss"] += loss_fn(logits, masks).item() * batch_size
        totals["dice"] += dice_score(preds, masks).item() * batch_size
        totals["iou"] += iou_score(preds, masks).item() * batch_size
        n_images += batch_size

    return {name: total / n_images for name, total in totals.items()}


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    checkpoint_path: Path,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    use_bf16: bool = USE_BF16,
) -> list[dict[str, float]]:
    """Train for num_epochs, scoring on val after each one.

    Whenever val mDice beats the best so far, the weights are saved to
    checkpoint_path. Later epochs can be worse than earlier ones (the model
    starts memorizing the train images), so "best" matters more than "last".

    If a scheduler is given, it is told the val mDice after every epoch and
    lowers the learning rate when that stops improving.

    Returns one dict per epoch: epoch, lr, train_loss, val_loss, val_dice,
    val_iou, seconds. Used later to plot the training curves.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    history = []
    width = len(str(num_epochs))  # so that "epoch  7/50" lines up with "epoch 10/50"

    for epoch in range(1, num_epochs + 1):
        lr = optimizer.param_groups[0]["lr"]  # the rate used during this epoch
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, use_bf16)
        val = evaluate(model, val_loader, loss_fn, device, use_bf16)
        seconds = time.perf_counter() - start

        if scheduler is not None:
            scheduler.step(val["dice"])

        is_best = val["dice"] > best_dice
        if is_best:
            best_dice = val["dice"]
            # state_dict(): every learned tensor by name. Only the weights are
            # saved, not the code: loading needs a UNet built the same way.
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_loss": val["loss"],
                    "val_dice": val["dice"],
                    "val_iou": val["iou"],
                },
                checkpoint_path,
            )

        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_dice": val["dice"],
            "val_iou": val["iou"],
            "seconds": seconds,
        })
        print(f"epoch {epoch:>{width}}/{num_epochs} | lr {lr:.1e} | train loss {train_loss:.4f} | "
              f"val loss {val['loss']:.4f} | mDice {val['dice']:.4f} | mIoU {val['iou']:.4f} | "
              f"{seconds:4.1f} s" + (" | best, saved" if is_best else ""))

    return history


def main() -> None:
    import argparse

    from dataset import get_dataloader
    from losses import BCEDiceLoss
    from model import UNet
    from viz import plot_history

    parser = argparse.ArgumentParser(description="Train the U-Net on Kvasir-SEG.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help=f"number of epochs (default: {NUM_EPOCHS} from config.py)")
    args = parser.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = get_dataloader("train")
    val_loader = get_dataloader("val")
    checkpoint_path = CHECKPOINTS_DIR / "best.pt"
    print(f"device: {device} | bf16: {USE_BF16 and device.type == 'cuda'} | "
          f"train {len(train_loader.dataset)}, val {len(val_loader.dataset)} images | "
          f"{args.epochs} epochs | seed {SEED}")

    model = UNet().to(device)
    loss_fn = BCEDiceLoss()
    # Adam gets the list of parameters it is allowed to change.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # mode="max": a higher val mDice is better (for a loss it would be "min").
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    )

    history = fit(model, train_loader, val_loader, loss_fn, optimizer, device,
                  args.epochs, checkpoint_path, scheduler)

    # Keep the numbers (to re-plot or compare runs later) and the picture.
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = OUTPUTS_DIR / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    curves_path = OUTPUTS_DIR / "training_curves.png"
    plot_history(history, curves_path)

    best = max(history, key=lambda h: h["val_dice"])
    total_minutes = sum(h["seconds"] for h in history) / 60
    print(f"\ndone in {total_minutes:.1f} min. best epoch {best['epoch']}: "
          f"val mDice {best['val_dice']:.4f}, mIoU {best['val_iou']:.4f}")

    # Check the saved file: load it into a brand-new model and score val again.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    reloaded = UNet().to(device)
    reloaded.load_state_dict(checkpoint["model_state"])
    scores = evaluate(reloaded, val_loader, loss_fn, device)
    print(f"reloaded {checkpoint_path.relative_to(ROOT)} (epoch {checkpoint['epoch']}): "
          f"val mDice {scores['dice']:.4f} (should match the best epoch)")
    print(f"saved {history_path.relative_to(ROOT)} and {curves_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
