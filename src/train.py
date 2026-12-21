"""Training: one optimization step, one epoch, and evaluation; the full loop comes later."""

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import LEARNING_RATE, USE_BF16
from metrics import dice_score, iou_score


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


if __name__ == "__main__":
    # Smoke test: python src/train.py
    # Val scores of a fresh model, one epoch of training, val scores again.
    import time

    from dataset import get_dataloader
    from losses import BCEDiceLoss
    from model import UNet

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = get_dataloader("train")
    val_loader = get_dataloader("val")
    print(f"device: {device} | bf16: {USE_BF16 and device.type == 'cuda'} | "
          f"train {len(train_loader.dataset)} images, val {len(val_loader.dataset)} images")

    model = UNet().to(device)
    loss_fn = BCEDiceLoss()
    # Adam gets the list of parameters it is allowed to change.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    def show(label: str, scores: dict[str, float]) -> None:
        print(f"{label:<22} val loss {scores['loss']:.4f} | "
              f"mDice {scores['dice']:.4f} | mIoU {scores['iou']:.4f}")

    show("before training:", evaluate(model, val_loader, loss_fn, device))

    start = time.perf_counter()
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    train_time = time.perf_counter() - start
    print(f"epoch 1: mean train loss {train_loss:.4f} ({train_time:.1f} s)")

    start = time.perf_counter()
    show("after 1 epoch:", evaluate(model, val_loader, loss_fn, device))
    print(f"evaluation time: {time.perf_counter() - start:.1f} s")
    if device.type == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
