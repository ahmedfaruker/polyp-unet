"""Final score: how good is the finished model on images it has never met?

The test split played no part in training or in any choice (model, learning
rate, input size, best epoch), so its score is the honest one. That only holds
if we do not go back and change the model because of what we see here.

Run once, for the final model: python scripts/score_test_split.py --name resnet34_352
To look for weaknesses and improve a model, use analyze_errors.py (val).
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from analyze_errors import predict, score_image
from config import CHECKPOINTS_DIR, OUTPUTS_DIR, ROOT, SEED
from dataset import get_dataloader
from model import load_model


def score_split(checkpoint: dict, split: str, device: torch.device) -> list[dict]:
    """Score every image of a split with a saved model. Returns one dict per image."""
    model = load_model(checkpoint, device)
    # Feed the size the model was trained on. Checkpoints from before the size
    # was stored were all trained at 256.
    loader = get_dataloader(split, image_size=checkpoint.get("image_size", 256))
    _, masks, preds = predict(model, loader, device)
    # Not shuffled, so row i of the predictions belongs to ids[i].
    return [{"id": image_id, **score_image(preds[i], masks[i])}
            for i, image_id in enumerate(loader.dataset.ids)]


def bootstrap_interval(values: list[float], n_resamples: int = 10_000) -> tuple[float, float]:
    """95% interval for the mean: how much it depends on which images we happened to get.

    Draws as many images as we have, with repetition, and takes their mean;
    repeats that many times. 95% of those means lie inside the interval.
    """
    scores = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator().manual_seed(SEED)
    picks = torch.randint(len(scores), (n_resamples, len(scores)), generator=generator)
    means = scores[picks].mean(dim=1)
    return means.quantile(0.025).item(), means.quantile(0.975).item()


def print_summary(rows: list[dict]) -> None:
    for key, label in [("dice", "mDice"), ("iou", "mIoU"),
                       ("precision", "precision"), ("recall", "recall")]:
        values = [r[key] for r in rows]
        low, high = bootstrap_interval(values)
        print(f"  {label:<9} {sum(values) / len(values):.4f}  (95% interval {low:.3f} to {high:.3f})")
    print(f"  images with Dice < 0.5: {sum(r['dice'] < 0.5 for r in rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the final model on the test split.")
    parser.add_argument("--name", required=True, help="the final run: checkpoints/<name>.pt")
    args = parser.parse_args()
    checkpoint_path = CHECKPOINTS_DIR / f"{args.name}.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"No checkpoint {checkpoint_path.relative_to(ROOT)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    rows = score_split(checkpoint, "test", device)

    print(f"{args.name} (epoch {checkpoint['epoch']}) on the test split, {len(rows)} images:")
    print_summary(rows)
    print(f"for comparison, on val: mDice {checkpoint['val_dice']:.4f}, mIoU {checkpoint['val_iou']:.4f}")

    csv_path = OUTPUTS_DIR / args.name / "test_scores.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["dice"]))
    print(f"saved {csv_path.relative_to(ROOT)} (worst first)")


if __name__ == "__main__":
    main()
