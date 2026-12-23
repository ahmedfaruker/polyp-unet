"""Error analysis: where does the trained model fail?

Scores every val image on its own, groups the scores by polyp size, and
draws the worst and the median predictions.

Uses val on purpose, not test. What we see here decides what we improve next,
and a split that influenced our decisions can no longer give an honest score.

Run: python scripts/analyze_errors.py --name baseline
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CHECKPOINTS_DIR, OUTPUTS_DIR, ROOT, USE_BF16
from dataset import get_dataloader
from metrics import dice_score, iou_score
from model import load_model
from viz import save_error_grid

N_SHOWN = 12  # images per picture


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the model over a loader. Returns (images, masks, preds) on the CPU, in loader order."""
    model.eval()
    all_images, all_masks, all_preds = [], [], []
    for images, masks in loader:
        # Same precision as in evaluate(), so the scores agree with training.
        bf16 = USE_BF16 and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(images.to(device))
        preds = (torch.sigmoid(logits.float()) > 0.5).float()
        all_images.append(images)
        all_masks.append(masks)
        all_preds.append(preds.cpu())
    return torch.cat(all_images), torch.cat(all_masks), torch.cat(all_preds)


def score_image(pred: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Scores for one image; pred and mask are binary tensors of shape (1, H, W).

    precision: how much of the predicted area is really polyp (low = predicts too much).
    recall:    how much of the real polyp was found (low = misses polyp).
    """
    hit = (pred * mask).sum().item()
    pred_area = pred.sum().item()
    true_area = mask.sum().item()
    return {
        # The metric functions expect a batch, so add a batch axis of size 1.
        "dice": dice_score(pred[None], mask[None]).item(),
        "iou": iou_score(pred[None], mask[None]).item(),
        # Nothing predicted -> no false alarm; no polyp -> nothing missed.
        "precision": hit / pred_area if pred_area > 0 else 1.0,
        "recall": hit / true_area if true_area > 0 else 1.0,
        "true_pct": 100 * true_area / mask.numel(),
        "pred_pct": 100 * pred_area / mask.numel(),
    }


def print_group(label: str, rows: list[dict]) -> None:
    def mean(key: str) -> float:
        return sum(r[key] for r in rows) / len(rows)

    print(f"{label:<26} {len(rows):>3} | {mean('dice'):.3f} | {mean('precision'):>9.3f} | "
          f"{mean('recall'):.3f} | {sum(r['dice'] < 0.5 for r in rows):>10}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis of a trained run on val.")
    parser.add_argument("--name", required=True, help="run to analyze: checkpoints/<name>.pt")
    args = parser.parse_args()
    checkpoint_path = CHECKPOINTS_DIR / f"{args.name}.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"No checkpoint {checkpoint_path.relative_to(ROOT)}: train it first with "
                         f"python scripts/train.py --name {args.name}")
    run_dir = OUTPUTS_DIR / args.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = load_model(checkpoint, device)

    # Feed the size the model was trained on. Checkpoints from before the size
    # was stored were all trained at 256.
    image_size = checkpoint.get("image_size", 256)
    loader = get_dataloader("val", image_size=image_size)
    images, masks, preds = predict(model, loader, device)
    # Val is not shuffled, so row i of the predictions belongs to ids[i].
    rows = [{"index": i, "id": image_id, **score_image(preds[i], masks[i])}
            for i, image_id in enumerate(loader.dataset.ids)]

    mean_dice = sum(r["dice"] for r in rows) / len(rows)
    print(f"checkpoint: epoch {checkpoint['epoch']}, input {image_size}x{image_size}, val mDice {checkpoint['val_dice']:.4f} | "
          f"recomputed here: {mean_dice:.4f}\n")

    print("How many images fall in each Dice range:")
    for low, high in [(0.0, 0.1), (0.1, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 1.01)]:
        n = sum(low <= r["dice"] < high for r in rows)
        print(f"  {low:.1f}-{min(high, 1.0):.1f}: {n:>3} {'#' * n}")

    # Three equally sized groups, from the smallest polyps to the largest.
    by_size = sorted(rows, key=lambda r: r["true_pct"])
    third = len(by_size) // 3
    groups = {"small": by_size[:third], "medium": by_size[third:-third], "large": by_size[-third:]}
    print(f"\n{'polyp size (% of image)':<26} {'n':>3} | {'mDice':>5} | precision | recall | Dice < 0.5")
    for name, group in groups.items():
        label = f"{name} ({group[0]['true_pct']:.1f}-{group[-1]['true_pct']:.1f}%)"
        print_group(label, group)
    print_group("all", rows)

    by_dice = sorted(rows, key=lambda r: r["dice"])
    print(f"\n{N_SHOWN} worst images:")
    print(f"{'id':<28} {'dice':>5} {'prec':>5} {'recall':>6} {'true %':>7} {'pred %':>7}")
    for r in by_dice[:N_SHOWN]:
        print(f"{r['id']:<28} {r['dice']:>5.2f} {r['precision']:>5.2f} {r['recall']:>6.2f} "
              f"{r['true_pct']:>7.1f} {r['pred_pct']:>7.1f}")

    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "val_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "index"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(by_dice)

    # The worst images show the failures; the median ones a typical result.
    middle = (len(by_dice) - N_SHOWN) // 2
    print()
    for name, chosen in [("worst", by_dice[:N_SHOWN]),
                         ("median", by_dice[middle:middle + N_SHOWN])]:
        index = [r["index"] for r in chosen]
        titles = [f"Dice {r['dice']:.2f} | polyp {r['true_pct']:.1f}%" for r in chosen]
        path = run_dir / f"val_{name}.png"
        save_error_grid(images[index], masks[index], preds[index], titles, path)
        print(f"saved {path.relative_to(ROOT)}")
    print(f"saved {csv_path.relative_to(ROOT)} (all {len(rows)} images, worst first)")


if __name__ == "__main__":
    main()
