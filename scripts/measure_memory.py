"""Measure GPU memory and speed of training steps: fp32 vs bf16, several batch sizes.

Used once to choose BATCH_SIZE; re-run after changing the model or IMAGE_SIZE.

Run: python scripts/measure_memory.py
"""

import sys
import time
from pathlib import Path

import torch

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import BASE_CHANNELS, IMAGE_SIZE, LEARNING_RATE
from dataset import get_dataloader
from losses import BCEDiceLoss
from model import UNet
from training import train_step

BATCH_SIZES = (8, 16)
WARMUP_STEPS = 3  # the first steps are slow (CUDA setup), not timed
TIMED_STEPS = 10

MB = 1024 ** 2


def measure(batch_size: int, use_bf16: bool, device: torch.device) -> None:
    """Run a few training steps at one setting and print memory and speed."""
    precision = "bf16" if use_bf16 else "fp32"
    # num_workers=0: we only need one batch, no point starting worker processes.
    images, masks = next(iter(get_dataloader("train", batch_size=batch_size, num_workers=0)))
    images, masks = images.to(device), masks.to(device)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = BCEDiceLoss()

    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(WARMUP_STEPS):
            train_step(model, images, masks, loss_fn, optimizer, use_bf16)

        # GPU work runs in the background; synchronize() waits for it to
        # finish, otherwise we would time only how fast Python queues it.
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(TIMED_STEPS):
            train_step(model, images, masks, loss_fn, optimizer, use_bf16)
        torch.cuda.synchronize()
        step_time = (time.perf_counter() - start) / TIMED_STEPS
    except torch.OutOfMemoryError:
        print(f"{precision:>9} | {batch_size:>5} | out of GPU memory")
        return

    # allocated: memory our tensors actually use.
    # reserved: what PyTorch has taken from the GPU (allocated + its cache).
    # Reserved is what has to fit in the card.
    allocated = torch.cuda.max_memory_allocated() / MB
    reserved = torch.cuda.max_memory_reserved() / MB
    print(f"{precision:>9} | {batch_size:>5} | {allocated:>9.0f} MB | {reserved:>8.0f} MB | "
          f"{step_time * 1000:>6.0f} ms | {batch_size / step_time:>6.1f} | "
          f"{800 // batch_size * step_time:>5.0f} s")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found: this script measures GPU memory.")

    device = torch.device("cuda")
    torch.manual_seed(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | total {total / MB:.0f} MB, "
          f"free now {free / MB:.0f} MB (Windows and other apps use the rest)")
    print(f"model: base_channels={BASE_CHANNELS}, input {IMAGE_SIZE}x{IMAGE_SIZE}\n")
    print(f"{'precision':>9} | {'batch':>5} | {'allocated':>12} | {'reserved':>11} | {'step':>9} | "
          f"{'img/s':>6} | {'epoch':>7}")

    for use_bf16 in (False, True):
        for batch_size in BATCH_SIZES:
            measure(batch_size, use_bf16, device)
            # Free everything before the next setting, so each one starts clean.
            torch.cuda.empty_cache()

    print("\nepoch = GPU time for 800 train images, without data loading.")
    print("A step time far above the others means memory spilled into shared system RAM.")


if __name__ == "__main__":
    main()
