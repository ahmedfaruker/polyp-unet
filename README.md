# polyp-unet

Polyp segmentation in colonoscopy images with a U-Net, trained on the
[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) dataset.

**Status:** the data pipeline and evaluation metrics are done and tested.
The U-Net model and training loop are next.

![Augmented training batch with ground-truth masks](outputs/batch_overlay.png)

*An augmented training batch: each image next to its ground-truth mask (green).*

## Dataset

Kvasir-SEG contains 1000 colonoscopy images with pixel-level polyp masks.
Images come in 333 different resolutions, from 332×487 to 1920×1072 pixels.

| Split | Images |
|-------|-------:|
| train | 800 |
| val   | 100 |
| test  | 100 |

The split is random with a fixed seed (42). The resulting ID lists are
committed in [`data/splits/`](data/splits/), so everyone trains and
evaluates on exactly the same images.

## Setup

Requires Python 3.12.

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset and extract it into `data/raw/`:

```bash
curl -L -o data/raw/kvasir-seg.zip https://datasets.simula.no/downloads/kvasir-seg.zip
unzip data/raw/kvasir-seg.zip -d data/raw/
```

The images should end up in `data/raw/Kvasir-SEG/images/` and the masks in
`data/raw/Kvasir-SEG/masks/`.

## Usage

Run everything from the project root, with the virtual environment active.

| Command | What it does |
|---------|--------------|
| `python src/make_splits.py` | Regenerates the split files (same result every time) |
| `python src/dataset.py` | Loads one batch per split and prints shapes and value ranges |
| `python src/metrics.py` | Computes Dice and IoU on small hand-checked examples |
| `python src/viz.py` | Saves an augmented training batch to `outputs/batch_overlay.png` |
| `python -m pytest -v` | Runs the metric tests |

## Project structure

```
polyp-unet/
├── data/
│   ├── raw/              # Kvasir-SEG (not tracked, see Setup)
│   └── splits/           # train.txt, val.txt, test.txt: image IDs
├── src/
│   ├── config.py         # paths, seed, image size, batch size, ...
│   ├── make_splits.py    # creates the fixed-seed split
│   ├── transforms.py     # augmentation (train) and preprocessing (val/test)
│   ├── dataset.py        # PyTorch Dataset and DataLoader
│   ├── metrics.py        # Dice and IoU
│   └── viz.py            # mask overlays
├── tests/
│   └── test_metrics.py
├── outputs/              # generated figures
├── pyproject.toml        # pytest configuration
└── requirements.txt
```

## Implementation notes

- **Preprocessing.** Images are resized to 256×256 and normalized with
  ImageNet statistics.
- **Augmentation (train only).** Flips, 90° rotations, a small affine
  transform (±10% scale, ±15° rotation, ±5% shift) and brightness/contrast
  jitter. Hue is left untouched because tissue color carries diagnostic
  information. Geometric transforms are applied to the image and the mask
  together.
- **Masks.** The masks are stored as JPGs, so compression leaves values
  between 0 and 255. They are thresholded at 127 to {0, 1} *before*
  augmentation. Masks are resized with nearest-neighbor interpolation, so
  they stay binary.
- **Metrics.** Dice and IoU are computed per image and then averaged over
  the batch (mDice / mIoU, as in the polyp segmentation literature). Pooling
  all pixels instead would let large polyps hide errors on small ones. An
  image where both the prediction and the ground truth are empty scores 1.0.
- **Class imbalance.** In some images the polyp covers only about 3–4% of the
  pixels. This is why a Dice-based loss term is planned for training.

## Roadmap

- [x] Data download, inspection and fixed-seed split
- [x] Dataset, DataLoader and augmentation
- [x] Dice and IoU with unit tests
- [ ] U-Net model
- [ ] Training loop (BCE + Dice loss)
- [ ] Evaluation on the test split and prediction visualizations
