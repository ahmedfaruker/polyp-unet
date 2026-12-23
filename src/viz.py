"""Visualization helpers: masks and errors on top of images, and training curves."""

from pathlib import Path

import cv2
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


def mark_polyp(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Copy of an (H, W, 3) uint8 image with the mask lightly tinted and outlined in green."""
    green = tuple(int(255 * c) for c in MASK_COLOR)
    marked = image.copy()
    # Lighter than overlay_mask: the tissue under the mark must stay visible.
    marked[mask] = (0.8 * image[mask] + 0.2 * np.array(green)).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    # Thicker line on larger images, so it looks the same when shown on a screen.
    thickness = max(2, round(max(mask.shape) / 250))
    return cv2.drawContours(marked, contours, -1, green, thickness)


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


# Error-map colors, chosen to stand out from pink tissue and from each other.
HIT_COLOR = (0.0, 0.85, 0.3)  # green: polyp, found
MISS_COLOR = (0.1, 0.35, 1.0)  # blue: polyp, missed
FALSE_COLOR = (1.0, 0.85, 0.0)  # yellow: predicted, but not polyp


def save_error_grid(
    images: torch.Tensor, masks: torch.Tensor, preds: torch.Tensor, titles: list[str], path: Path
) -> None:
    """Save a grid of [image | error map] pairs, two pairs per row."""
    images_np = denormalize(images)
    masks_np = masks[:, 0].cpu().numpy().astype(bool)
    preds_np = preds[:, 0].cpu().numpy().astype(bool)

    n_rows = int(np.ceil(len(images_np) / 2))
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, n_rows * 3.2 + 0.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, image in enumerate(images_np):
        ax_image, ax_error = axes[i // 2, (i % 2) * 2:(i % 2) * 2 + 2]
        error = image.copy()
        for region, color in [
            (masks_np[i] & preds_np[i], HIT_COLOR),
            (masks_np[i] & ~preds_np[i], MISS_COLOR),
            (~masks_np[i] & preds_np[i], FALSE_COLOR),
        ]:
            error[region] = 0.5 * image[region] + 0.5 * np.array(color)
        ax_image.imshow(image)
        ax_image.set_title(titles[i], fontsize=10, loc="left")
        ax_error.imshow(error)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (HIT_COLOR, MISS_COLOR, FALSE_COLOR)]
    fig.legend(handles, ["found", "missed", "false alarm"], loc="upper center", ncol=3,
               frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, facecolor="white")
    plt.close(fig)


# Training-curve colors: the first two slots of a colorblind-safe palette
# (blue, orange), and text inks that stay readable on white.
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"


def _style_axis(ax: plt.Axes, title: str) -> None:
    """Quiet axes: light horizontal grid, no box, muted tick labels."""
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.set_xlabel("epoch", color=TEXT_MUTED, fontsize=9)


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    """Save the training curves: losses, val scores and learning rate, one panel each.

    The best epoch (highest val mDice, the saved checkpoint) is marked with a
    dotted line in every panel.
    """
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_dice"])

    fig, (ax_loss, ax_score, ax_lr) = plt.subplots(
        1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.7]}
    )

    # Losses: the gap between them shows memorization (train keeps falling,
    # val stops or rises).
    ax_loss.plot(epochs, [h["train_loss"] for h in history], color=SERIES_1, lw=2, label="train")
    ax_loss.plot(epochs, [h["val_loss"] for h in history], color=SERIES_2, lw=2, label="val")
    _style_axis(ax_loss, "Loss (BCE + Dice)")
    ax_loss.legend(frameon=False, fontsize=9, labelcolor=TEXT)

    ax_score.plot(epochs, [h["val_dice"] for h in history], color=SERIES_1, lw=2, label="val mDice")
    ax_score.plot(epochs, [h["val_iou"] for h in history], color=SERIES_2, lw=2, label="val mIoU")
    ax_score.set_ylim(0, 1)
    _style_axis(ax_score, "Val scores")
    ax_score.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    # Label to the left of the point when it sits in the right half, so it stays inside.
    in_right_half = best["epoch"] > (epochs[0] + epochs[-1]) / 2
    ax_score.annotate(
        f"best: epoch {best['epoch']}\nmDice {best['val_dice']:.3f}",
        xy=(best["epoch"], best["val_dice"]), xytext=(-10 if in_right_half else 10, 10),
        textcoords="offset points", ha="right" if in_right_half else "left", va="bottom",
        fontsize=9, color=TEXT,
    )
    ax_score.plot(best["epoch"], best["val_dice"], "o", ms=7, color=SERIES_1,
                  markeredgecolor="white", markeredgewidth=2)

    # Log scale: each halving by the scheduler is an equal step down.
    ax_lr.step(epochs, [h["lr"] for h in history], where="post", color=SERIES_1, lw=2)
    ax_lr.set_yscale("log")
    # One tick per rate actually used (1.0e-03, 5.0e-04, ...), no minor ticks.
    rates = sorted({h["lr"] for h in history})
    ax_lr.set_yticks(rates, [f"{r:.1e}" for r in rates])
    ax_lr.minorticks_off()
    if len(rates) == 1:
        ax_lr.set_ylim(rates[0] / 2, rates[0] * 2)
    _style_axis(ax_lr, "Learning rate")

    for ax in (ax_loss, ax_score, ax_lr):
        ax.axvline(best["epoch"], color=TEXT_MUTED, lw=1, ls=":")
        # Half an epoch of room on each side, so end points are not cut off.
        ax.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white")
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
