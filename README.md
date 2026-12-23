# polyp-unet

Polyp segmentation in colonoscopy images with a U-Net, trained on the
[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) dataset.

**Final result:** mDice **0.908** and mIoU **0.853** on the 100 test images,
with a pretrained ResNet34 encoder and 352×352 inputs. A U-Net written from
scratch is the baseline.

## Results

### Test split

Scored once, with the final model (resnet34_352), after all choices were made
on the validation split:

| Metric | Test | 95% interval | Val |
|--------|-----:|-------------:|----:|
| mDice     | **0.908** | 0.878–0.933 | 0.908 |
| mIoU      | **0.853** | 0.818–0.884 | 0.853 |
| Precision | 0.911 | 0.876–0.940 | 0.946 |
| Recall    | 0.926 | 0.897–0.947 | 0.900 |

The interval is a bootstrap over the images. 78 of the 100 images reach a Dice
of 0.9 or more, 3 stay below 0.5: one small polyp is missed completely, and in
the other two the model marks far more than the polyp. See
[Dataset](#dataset) for a limit of this split.

### Experiments (validation split)

| Run | Val mDice | Val mIoU | Training |
|-----|----------:|---------:|----------|
| **resnet34_352** (resnet34 on 352×352 inputs) | **0.908** | **0.853** | 50 epochs, 11 min on an RTX 3060 Laptop |
| resnet34 (U-Net with an ImageNet-pretrained ResNet34 encoder) | 0.897 | 0.840 | 50 epochs, 7 min |
| resnet34_scratch (the same network, random weights) | 0.830 | 0.752 | 50 epochs, 6 min |
| baseline (U-Net from scratch) | 0.811 | 0.719 | 50 epochs, 19 min |
| zoom (baseline + random zoom up to 2×) | 0.676 | 0.558 | 50 epochs, 20 min |

All runs except resnet34_352 use 256×256 inputs. The best epoch of each run was
picked on the same images, so these scores can be slightly optimistic.

![Training curves of resnet34](outputs/resnet34/training_curves.png)

**Pretrained encoder.** mDice by polyp size, on the same 100 validation images:

| Polyp size (% of image) | Images | baseline | resnet34_scratch | resnet34 | resnet34 recall |
|-------------------------|-------:|---------:|-----------------:|---------:|----------------:|
| small (0.7–10.0%)   | 33 | 0.806 | 0.801 | 0.906 | 0.944 |
| medium (10.1–21.8%) | 34 | 0.885 | 0.886 | 0.950 | 0.946 |
| large (22.4–71.7%)  | 33 | 0.738 | 0.803 | 0.834 | 0.800 |

resnet34 is better in every group. Large polyps remain the weak spot: 5 of the 6
images with Dice below 0.5 are large polyps of which only a part is found.

**What the pretraining brings.** resnet34 and resnet34_scratch differ only in
the starting weights of the encoder. Those weights account for +0.067 of the
+0.086 mDice gain over the baseline (95% bootstrap interval over the images:
0.035 to 0.103), mostly on small and medium polyps. The rest, +0.020, comes
from the different architecture and learning rate (1e-4 instead of 1e-3); it
is not clearly different from zero overall (−0.009 to 0.046), but it is on
large polyps (+0.065). Each network was trained once, so the variation between
training runs is not included, and 1e-4 was tuned only for the pretrained one.

![The 12 worst validation images of resnet34](outputs/resnet34/val_worst.png)

*The 12 worst validation images. Green: found, blue: missed, yellow: false
alarm. [Typical predictions](outputs/resnet34/val_median.png) look much better.*

**Larger input.** At 352×352 mDice rises from 0.897 to 0.908: small 0.924,
medium 0.949, large 0.849. This is a small gain that 100 images cannot confirm
(95% bootstrap interval −0.007 to 0.032), and most of it comes from a single
image that went from 0.20 to 0.90. Three images instead of six have Dice below
0.5. The remaining failures are the same as before: large, flat polyps of which
only the most prominent part is found
([worst](outputs/resnet34_352/val_worst.png),
[typical](outputs/resnet34_352/val_median.png) predictions).

**Where the baseline fails.** Large polyps are the main weakness: the model
finds a part of them and calls the rest background (high precision, low
recall).

| Polyp size (% of image) | Images | mDice | Precision | Recall |
|-------------------------|-------:|------:|----------:|-------:|
| small (0.7–10.0%)   | 33 | 0.806 | 0.795 | 0.863 |
| medium (10.1–21.8%) | 34 | 0.885 | 0.901 | 0.884 |
| large (22.4–71.7%)  | 33 | 0.738 | 0.973 | 0.650 |

See its [training curves](outputs/baseline/training_curves.png),
[worst](outputs/baseline/val_worst.png) and
[typical](outputs/baseline/val_median.png) predictions.

**Zoom experiment (not adopted).** Random zoom up to 2× was meant to show the
model more large polyps. It made every size group worse. The model underfits:
it scores 0.68 even on its own training images (baseline: 0.86). The harder
images slowed learning down, and the scheduler then cut the learning rate
twice by epoch 25. So this shows that the zoom does not help within this
50-epoch setup, not that zooming is useless in general.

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

The dataset has no patient IDs, so the split cannot keep a patient's images
together. A comparison of thumbnails found one test image with a nearly
identical twin in train, and one such val image. Scores on new patients may
therefore be somewhat lower.

## Setup

Requires Python 3.12.

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
# Windows with an NVIDIA GPU: install the CUDA build of PyTorch first
# (plain pip would install the CPU-only one):
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Training also runs on the CPU, but too slowly to be practical. With the
default settings it needs about 2.3 GB of GPU memory.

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
| `python scripts/train.py --name baseline` | Trains for 50 epochs and keeps the best one by val mDice in `checkpoints/baseline.pt`; history and curves go to `outputs/baseline/` |
| `python scripts/train.py --name try --epochs 3` | A quick try, about 1 minute |
| `python scripts/train.py --name resnet34 --model resnet34 --lr 1e-4` | Trains a U-Net with a ResNet34 encoder pretrained on ImageNet (downloads the weights the first time) |
| `python scripts/train.py --name resnet34_scratch --model resnet34 --no-pretrained --lr 1e-4` | The same network from random weights, to measure what the pretraining brings |
| `python scripts/train.py --name resnet34_352 --model resnet34 --lr 1e-4 --image-size 352` | The pretrained network on larger inputs (352×352 instead of 256×256) |
| `python scripts/analyze_errors.py --name baseline` | Scores every val image, groups them by polyp size and draws the worst ones |
| `python scripts/score_test_split.py --name resnet34_352` | The final score: runs the finished model on the test split, once |
| `python scripts/predict.py path/to/image.jpg` | Marks the polyp in your own image and saves the result to `outputs/predictions/` (needs `checkpoints/resnet34_352.pt`; `--name` picks another run) |
| `python scripts/overfit_batch.py` | Sanity check: the model must be able to memorize one batch |
| `python scripts/measure_memory.py` | GPU memory and speed per batch size, fp32 vs bf16 |
| `python scripts/make_splits.py` | Regenerates the split files (same result every time) |
| `python -m pytest -v` | Runs the tests |

`--name` identifies a run. Training again with the same name overwrites it.

**Limits of `predict.py`.** This is a learning project, not a medical device.
Every Kvasir-SEG image contains a polyp, so the model never learned what an
image without one looks like: in a rough check on 27 polyp-free crops of
validation images it still marked something in 11.

Most modules in `src/` can also be run directly as quick checks:

| Command | What it does |
|---------|--------------|
| `python src/dataset.py` | Loads one batch per split and prints shapes and value ranges; checks the augmentation randomness |
| `python src/metrics.py` | Computes Dice and IoU on small hand-checked examples |
| `python src/losses.py` | Computes the losses on small hand-checked examples |
| `python src/viz.py` | Saves an augmented training batch to `outputs/batch_overlay.png` |
| `python src/model.py` | Runs the U-Net on a real batch (on the GPU if available) and prints shapes, GPU memory and parameter counts |

## Project structure

```
polyp-unet/
├── data/
│   ├── raw/              # Kvasir-SEG (not tracked, see Setup)
│   └── splits/           # train.txt, val.txt, test.txt: image IDs
├── src/                  # modules, imported by the scripts and tests
│   ├── config.py         # paths, seed, image size, batch size, learning rate, ...
│   ├── transforms.py     # augmentation (train) and preprocessing (val/test)
│   ├── dataset.py        # PyTorch Dataset and DataLoader
│   ├── metrics.py        # Dice and IoU
│   ├── losses.py         # soft Dice and BCE + Dice
│   ├── model.py          # U-Net from scratch; choice of model by name
│   ├── training.py       # training step, epoch, evaluation, full loop
│   └── viz.py            # mask overlays, error maps, training curves
├── scripts/              # programs to run
│   ├── make_splits.py
│   ├── train.py
│   ├── analyze_errors.py
│   ├── score_test_split.py
│   ├── predict.py
│   ├── overfit_batch.py
│   └── measure_memory.py
├── tests/
├── checkpoints/          # model weights, <run name>.pt (not tracked)
├── outputs/              # figures and scores, one folder per run
├── pyproject.toml        # pytest configuration
└── requirements.txt
```

## Implementation notes

- **Preprocessing.** Images are resized to 256×256 (`--image-size` changes
  this) and normalized with ImageNet statistics.
- **Augmentation (train only).** Flips, 90° rotations, a small affine
  transform (±10% scale, ±15° rotation, ±5% shift) and brightness/contrast
  jitter. Hue is left untouched because tissue color carries diagnostic
  information. Geometric transforms are applied to the image and the mask
  together ([example batch](outputs/batch_overlay.png)).
- **Masks.** The masks are stored as JPGs, so compression leaves values
  between 0 and 255. They are thresholded at 127 to {0, 1} *before*
  augmentation. Masks are resized with nearest-neighbor interpolation, so
  they stay binary.
- **Metrics.** Dice and IoU are computed per image and then averaged over
  the batch (mDice / mIoU, as in the polyp segmentation literature). Pooling
  all pixels instead would let large polyps hide errors on small ones. An
  image where both the prediction and the ground truth are empty scores 1.0.
- **Loss.** BCE + soft Dice. In some images the polyp covers only a few
  percent of the pixels, so BCE alone can score well by predicting mostly
  background; the Dice term looks at the overlap itself.
- **Training.** Adam with learning rate 1e-3 and batch size 8. The rate is
  halved when val mDice has not improved for more than 5 epochs. The epoch
  with the best val mDice is kept.
- **Mixed precision.** On the GPU the forward pass runs in bf16, which is
  1.75× faster than fp32 and needs about 40% less memory.
- **Reproducibility.** Seed 42 covers initialization, shuffling and
  augmentation. Albumentations keeps its own random state, so every DataLoader
  worker is seeded separately; otherwise all workers would apply the same
  augmentations.
- **Model.** A U-Net written from scratch, following the original paper:
  four downsampling steps (max pooling + two 3×3 conv/BatchNorm/ReLU) and
  four upsampling steps (transposed conv + skip connection + two 3×3 convs),
  then a 1×1 conv. The first block has 64 channels, doubled at every level
  down to 1024 (31.0M parameters; `BASE_CHANNELS` in `config.py`).
  The model outputs one logit per pixel, shape `(B, 1, H, W)`; the sigmoid
  is applied inside the loss and before thresholding at 0.5. Height and
  width must be multiples of 16, and the model raises a clear error
  otherwise.

## Roadmap

- [x] Data download, inspection and fixed-seed split
- [x] Dataset, DataLoader and augmentation
- [x] Dice and IoU with unit tests
- [x] U-Net model with unit tests
- [x] Training loop (BCE + Dice loss) and baseline run
- [x] Error analysis on the validation split
- [x] Experiment: stronger zoom augmentation (did not help)
- [x] Comparison with a pretrained encoder
- [x] Control: the same ResNet34 network without pretrained weights
- [x] Experiment: larger input (352×352): small gain
- [x] Final evaluation on the test split: mDice 0.908, mIoU 0.853
- [x] Script to mark the polyp in any image
