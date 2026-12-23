"""Train a U-Net on Kvasir-SEG and keep the best epoch by val mDice.

Run: python scripts/train.py --name baseline        (NUM_EPOCHS from config.py)
     python scripts/train.py --name try --epochs 3  (a quick try)
     python scripts/train.py --name resnet34 --model resnet34 --lr 1e-4
     python scripts/train.py --name resnet34_scratch --model resnet34 --no-pretrained --lr 1e-4
     python scripts/train.py --name resnet34_352 --model resnet34 --lr 1e-4 --image-size 352

Writes checkpoints/<name>.pt, outputs/<name>/history.json and
outputs/<name>/training_curves.png.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import (
    CHECKPOINTS_DIR,
    IMAGE_SIZE,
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
from dataset import get_dataloader
from losses import BCEDiceLoss
from model import MODEL_NAMES, build_model, load_model
from training import evaluate, fit, seed_everything
from viz import plot_history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a U-Net on Kvasir-SEG.")
    # Required, so that a quick try can never overwrite a real run by accident.
    parser.add_argument("--name", required=True,
                        help="name of this run, e.g. baseline; same name = overwrite")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help=f"number of epochs (default: {NUM_EPOCHS} from config.py)")
    parser.add_argument("--model", choices=MODEL_NAMES, default="unet",
                        help="unet: from scratch (default); resnet34: pretrained encoder")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="start resnet34 from random weights instead of ImageNet ones")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help=f"starting learning rate (default: {LEARNING_RATE} from config.py)")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE,
                        help=f"input height and width, a multiple of 32 (default: {IMAGE_SIZE} from config.py)")
    args = parser.parse_args()
    # The encoder halves the image 5 times (2^5 = 32); every half must be whole.
    if args.image_size < 32 or args.image_size % 32 != 0:
        parser.error(f"--image-size must be a multiple of 32, got {args.image_size}")
    if args.no_pretrained and args.model == "unet":
        parser.error("--no-pretrained needs --model resnet34: unet always starts random")
    weights = "random" if args.no_pretrained or args.model == "unet" else "imagenet encoder"

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = get_dataloader("train", image_size=args.image_size)
    val_loader = get_dataloader("val", image_size=args.image_size)
    checkpoint_path = CHECKPOINTS_DIR / f"{args.name}.pt"
    run_dir = OUTPUTS_DIR / args.name
    print(f"run: {args.name} | model: {args.model} ({weights}) | input: {args.image_size}x{args.image_size} | lr: {args.lr:g} | device: {device} | bf16: {USE_BF16 and device.type == 'cuda'} | "
          f"train {len(train_loader.dataset)}, val {len(val_loader.dataset)} images | "
          f"{args.epochs} epochs | seed {SEED}")

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    loss_fn = BCEDiceLoss()
    # Adam gets the list of parameters it is allowed to change.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # mode="max": a higher val mDice is better (for a loss it would be "min").
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    )

    history = fit(model, train_loader, val_loader, loss_fn, optimizer, device,
                  args.epochs, checkpoint_path, scheduler, model_name=args.model,
                  image_size=args.image_size)

    # Keep the numbers (to re-plot or compare runs later) and the picture.
    run_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    curves_path = run_dir / "training_curves.png"
    plot_history(history, curves_path)

    best = max(history, key=lambda h: h["val_dice"])
    total_minutes = sum(h["seconds"] for h in history) / 60
    print(f"\ndone in {total_minutes:.1f} min. best epoch {best['epoch']}: "
          f"val mDice {best['val_dice']:.4f}, mIoU {best['val_iou']:.4f}")

    # Check the saved file: load it into a brand-new model and score val again.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    reloaded = load_model(checkpoint, device)
    scores = evaluate(reloaded, val_loader, loss_fn, device)
    print(f"reloaded {checkpoint_path.relative_to(ROOT)} (epoch {checkpoint['epoch']}): "
          f"val mDice {scores['dice']:.4f} (should match the best epoch)")
    print(f"saved {history_path.relative_to(ROOT)} and {curves_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
