# Polyp segmentation with a U-Net

Finding polyps in colonoscopy images, pixel by pixel, with PyTorch. Trained and
evaluated on the public [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/)
dataset.

**Result:** mean Dice **0.908** and mean IoU **0.853** on 100 test images that
played no part in training or model selection.

![Four typical predictions](outputs/resnet34_352/examples.png)

*Four typical predictions: the validation images closest to the median Dice
(0.96; a few poor predictions pull the mean lower). Green: found, blue: missed,
yellow: false alarm.*

This is a learning project, not a medical device. Do not use it for diagnosis.

## Results

### Test set

The final model (U-Net with a pretrained ResNet34 encoder, 352×352 input),
scored once, after all choices had been made on the validation set:

| Metric | Test | 95% interval |
|--------|-----:|-------------:|
| Mean Dice | **0.908** | 0.878–0.933 |
| Mean IoU  | **0.853** | 0.818–0.884 |
| Precision | 0.911 | 0.876–0.940 |
| Recall    | 0.926 | 0.897–0.947 |

Scores are computed per image and then averaged. The intervals are a bootstrap
over the test images.

### Experiments (validation set)

| Run | Model | Input | Mean Dice | Mean IoU |
|-----|-------|------:|----------:|---------:|
| `resnet34_352` (final) | U-Net, ResNet34 encoder pretrained on ImageNet | 352 | **0.908** | **0.853** |
| `resnet34` | the same | 256 | 0.897 | 0.840 |
| `resnet34_scratch` | the same, random starting weights | 256 | 0.830 | 0.752 |
| `baseline` | U-Net implemented from scratch | 256 | 0.811 | 0.719 |
| `zoom` | baseline + random zoom up to 2× | 256 | 0.676 | 0.558 |

- **Pretraining matters most.** `resnet34` and `resnet34_scratch` differ only in
  the encoder's starting weights, and that alone brings +0.067 Dice (95%
  interval 0.035 to 0.103).
- **Larger input helps a little at best.** The gain of +0.011 is within the
  noise of 100 images (−0.007 to 0.032).
- **Strong zoom augmentation hurt.** The model underfitted within 50 epochs.

Each run was trained once, with the same seed, so the variation between
training runs is not measured. The best epoch was picked on these same images,
which makes validation scores slightly optimistic.

### Limitations

- **It expects a polyp.** Every Kvasir-SEG image contains one, so the model
  never saw an image without a polyp. In a rough check on 27 polyp-free crops of
  validation images it still marked something in 11.
- **Large, flat polyps are often only partly found**: on the validation set the
  model marks the prominent part and misses the flat rest
  ([worst predictions](outputs/resnet34_352/val_worst.png)).
- **New patients may score lower.** The dataset has no patient IDs, so images of
  one patient can be in both the training and the test set. One test image has a
  nearly identical twin in the training set.

## Setup

Tested with Python 3.12 on Windows 11 with an NVIDIA RTX 3060 Laptop GPU (6 GB).

```bash
git clone https://github.com/ahmedfaruker/polyp-unet.git
cd polyp-unet
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate

# Windows with an NVIDIA GPU: run this first, plain pip installs the CPU build.
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download [kvasir-seg.zip](https://datasets.simula.no/downloads/kvasir-seg.zip)
and extract it into `data/raw/`, so that the images are in
`data/raw/Kvasir-SEG/images/` and the masks in `data/raw/Kvasir-SEG/masks/`.

## Usage

Run everything from the project root.

```bash
# Train the final model (about 11 minutes on the GPU above).
python scripts/train.py --name resnet34_352 --model resnet34 --lr 1e-4 --image-size 352

# Mark the polyp in an image; the result goes to outputs/predictions/.
python scripts/predict.py path/to/image.jpg

# Score a run on the validation set, by polyp size, and draw its worst predictions.
python scripts/analyze_errors.py --name resnet34_352

# Score the final model on the test set.
python scripts/score_test_split.py --name resnet34_352

# Run the tests (no dataset needed).
python -m pytest
```

The trained weights are not in the repository, so train the model before using
the other scripts. The other runs of the table, except `zoom`, whose
augmentation is no longer in the code:

```bash
python scripts/train.py --name baseline
python scripts/train.py --name resnet34 --model resnet34 --lr 1e-4
python scripts/train.py --name resnet34_scratch --model resnet34 --no-pretrained --lr 1e-4
```

## How it works

- **Data.** 1000 images, split at random (seed 42) into 800 for training, 100
  for validation and 100 for testing. The image IDs are in
  [`data/splits/`](data/splits/).
- **Models.** The baseline U-Net in [`src/model.py`](src/model.py) follows the
  original paper, with batch normalization and padded convolutions added (31.0M
  parameters). The ResNet34 version comes from
  [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
  (24.4M).
- **Augmentation.** Flips, 90° rotations, small affine transforms, brightness
  and contrast. Hue is left alone, because tissue color carries diagnostic
  information.
- **Training.** BCE + soft Dice loss, Adam, batch size 8, 50 epochs, bf16 mixed
  precision. The learning rate starts at 1e-4 (baseline: 1e-3) and is halved
  when the validation Dice stops improving; the best epoch is kept.

```
src/       data loading, model, losses, metrics, training loop, drawing
scripts/   programs to run: training, evaluation, prediction, sanity checks
tests/     unit tests
data/      split files; the dataset itself goes to data/raw/ (not tracked)
outputs/   scores, training curves and example predictions of each run
```

## License and references

The code is released under the [MIT License](LICENSE). It does not cover the
dataset: Kvasir-SEG may be used for research and educational purposes only; commercial
use needs written permission from its authors (see the
[dataset page](https://datasets.simula.no/kvasir-seg/)). The example images in
`outputs/` come from this dataset.

- D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange, D. Johansen,
  H. D. Johansen. *Kvasir-SEG: A Segmented Polyp Dataset.* International
  Conference on Multimedia Modeling, 2020, pp. 451–462.
  [doi:10.1007/978-3-030-37734-2_37](https://doi.org/10.1007/978-3-030-37734-2_37)
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for
  Biomedical Image Segmentation.* MICCAI, 2015.
  [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
