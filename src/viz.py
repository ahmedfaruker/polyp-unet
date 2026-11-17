"""Visualization helpers: draw masks on top of images."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to file only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import MEAN, OUTPUTS_DIR, SEED, STD

MASK_COLOR = (0.0, 1.0, 0.0)  # green
MASK_ALPHA = 0.4  # 0 = invisible, 1 = solid


def denormalize(images: torch.Tensor) -> np.ndarray:
    """Undo Normalize + ToTensorV2: (B, 3, H, W) tensor -> (B, H, W, 3) array in [0, 1].

    Without this, normalized values (about -2..2.6) would be shown as
    clipped, washed-out colors.
    """
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    images = images.cpu() * std + mean  # inverse of (x - mean) / std
    images = images.clamp(0, 1)
    return images.permute(0, 2, 3, 1).numpy()  # channels last for matplotlib


def overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend a binary (H, W) mask onto an (H, W, 3) image as a translucent color."""
    color = np.array(MASK_COLOR, dtype=image.dtype)
    blended = image.copy()
    polyp = mask.astype(bool)
    blended[polyp] = (1 - MASK_ALPHA) * image[polyp] + MASK_ALPHA * color
    return blended


def save_batch_overlay(images: torch.Tensor, masks: torch.Tensor, path: Path) -> None:
    """Save a grid: for each sample, the image and the image with its mask overlaid."""
    images_np = denormalize(images)
    masks_np = masks[:, 0].cpu().numpy()  # (B, 1, H, W) -> (B, H, W)

    n = len(images_np)
    n_cols = 4  # 2 samples per row: [image | overlay] [image | overlay]
    n_rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = np.atleast_2d(axes)

    for i in range(n_rows * 2):
        ax_image = axes[i // 2, (i % 2) * 2]
        ax_overlay = axes[i // 2, (i % 2) * 2 + 1]
        ax_image.axis("off")
        ax_overlay.axis("off")
        if i >= n:
            continue
        ax_image.imshow(images_np[i])
        ax_image.set_title(f"#{i} image", fontsize=9)
        ax_overlay.imshow(overlay_mask(images_np[i], masks_np[i]))
        ax_overlay.set_title(f"#{i} mask ({masks_np[i].mean() * 100:.1f}% polyp)", fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    # Day-1 deliverable: python src/viz.py
    from dataset import get_dataloader

    torch.manual_seed(SEED)  # same batch selection every run
    # Train loader on purpose: we want to check that augmentation moves
    # the mask together with the image. num_workers=0: one batch only,
    # not worth starting worker processes.
    loader = get_dataloader("train", num_workers=0)
    images, masks = next(iter(loader))

    out_path = OUTPUTS_DIR / "batch_overlay.png"
    save_batch_overlay(images, masks, out_path)
    print(f"Saved {len(images)} samples -> {out_path.relative_to(OUTPUTS_DIR.parent)}")
