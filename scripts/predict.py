"""Mark the polyp in one image and save the picture.

Works on any image file, at its own size; no mask is needed.

Run: python scripts/predict.py path/to/image.jpg
Writes outputs/predictions/<image name>.png: the original next to the marked copy.

A learning project, not a medical device: do not use it for diagnosis.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# The project's modules live in src/; make them importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CHECKPOINTS_DIR, FINAL_RUN, OUTPUTS_DIR, USE_BF16
from model import load_model
from transforms import get_eval_transforms
from viz import mark_polyp


def read_image(path: Path) -> np.ndarray:
    """Read an image file as an (H, W, 3) RGB uint8 array."""
    # cv2.imread cannot open Windows paths with letters like "ş" or "ğ", so
    # Python reads the bytes and OpenCV only decodes them.
    data = np.frombuffer(path.read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Not a readable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an RGB array as a PNG (through bytes, for the same reason as above)."""
    _, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


@torch.no_grad()
def predict_mask(
    model: nn.Module, image: np.ndarray, image_size: int, device: torch.device
) -> np.ndarray:
    """Find the polyp in an RGB image. Returns a boolean (H, W) mask of the image's own size."""
    model.eval()
    # Same preprocessing as for val and test: resize + normalize.
    x = get_eval_transforms(image_size)(image=image)["image"]
    x = x[None].to(device)  # the model expects a batch: (3, H, W) -> (1, 3, H, W)
    bf16 = USE_BF16 and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    # Back to the original size first, threshold second: this way the outline
    # is smooth. Enlarging a finished 0/1 mask would give it a staircase edge.
    logits = F.interpolate(logits.float(), size=image.shape[:2], mode="bilinear",
                           align_corners=False)
    return (torch.sigmoid(logits) > 0.5)[0, 0].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mark the polyp in one image.")
    parser.add_argument("image", type=Path, help="path to an image file (jpg, png, ...)")
    parser.add_argument("--name", default=FINAL_RUN,
                        help=f"run to use: checkpoints/<name>.pt (default: {FINAL_RUN})")
    args = parser.parse_args()
    checkpoint_path = CHECKPOINTS_DIR / f"{args.name}.pt"
    for path in (args.image, checkpoint_path):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    try:
        image = read_image(args.image)
    except ValueError as error:
        parser.error(str(error))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = load_model(checkpoint, device)
    # Checkpoints from before the size was stored were all trained at 256.
    mask = predict_mask(model, image, checkpoint.get("image_size", 256), device)

    out_path = OUTPUTS_DIR / "predictions" / f"{args.image.stem}.png"
    save_image(out_path, np.hstack([image, mark_polyp(image, mask)]))

    height, width = mask.shape
    print(f"image: {args.image.name}, {width}x{height} pixels | model: {args.name}")
    if mask.any():
        print(f"marked as polyp: {100 * mask.mean():.1f}% of the image")
    else:
        print("no polyp found")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
