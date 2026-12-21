# CLAUDE.md

Polyp segmentation with a U-Net on Kvasir-SEG. A learning project: the user is
new to deep learning and builds it step by step, one day-plan at a time.

## How to work with the user

- **Language:** always reply in Turkish. Everything inside code is English:
  comments, docstrings, print/error messages, identifiers.
- **Small steps:** do only the step the user asks for, then stop and wait.
  Break each day's plan into numbered steps of about the size of
  "unzip the dataset".
- **Teach:** after each step, explain what the code does and why, with
  simple concepts first (the user asked for explanations of tensors, batches,
  DataLoader, etc.). The user may ask Claude to write code they cannot write yet.
- **Suggest better alternatives** when a tool or approach has a clearly
  better option, with the reason. The user decides.
- **Show outputs:** the user cannot see tool output. Paste the real command
  output into the reply before drawing conclusions from it.
- **"Try it" commands** must run a file from the terminal
  (e.g. `python src/dataset.py`), never Python REPL snippets. If a module has
  nothing runnable, add an `if __name__ == "__main__":` smoke test.
- **Git:** the user makes the commits; do not commit yourself.
  Whenever the work reaches a good moment to commit, tell the user
  unprompted and suggest an English commit message. Judge it on the spot;
  do not plan commit points in advance. A good moment: a finished piece that
  works (`pytest` passes) and fits in one line; rule of thumb: "if the next
  step breaks everything, would I want to come back here?" Not every step
  (pure experiments are not commits), but not once a day either.

## Environment

- Windows 11, PowerShell. Virtual environment in `.venv/` (Python 3.12.3):
  torch 2.14.1+cu126, albumentations 2.0.8, OpenCV 5.1.0.
  GPU: NVIDIA GeForce RTX 3060 Laptop, 6.0 GB.
- Run Python as `.venv/Scripts/python.exe` (the system Python 3.14 has no
  project packages). Run everything from the project root.
- Plain `ls` hides dot-folders: use `ls -a` before saying `.venv` or
  `.gitignore` is missing.
- Modules in `src/` import each other flatly (`from config import ...`).
  Running `python src/x.py` puts `src/` on the path; `pyproject.toml` sets
  `pythonpath = ["src"]` for pytest.
- With `num_workers > 0`, Windows re-imports the script in every worker, so
  every entry point needs an `if __name__ == "__main__":` guard.

## Commands

| Command | Purpose |
|---------|---------|
| `python src/make_splits.py` | Regenerate `data/splits/*.txt` (deterministic) |
| `python src/dataset.py` | Smoke test: one batch per split, shapes and ranges |
| `python src/metrics.py` | Smoke test: Dice/IoU on hand-checked examples |
| `python src/viz.py` | Save an augmented train batch to `outputs/batch_overlay.png` |
| `python src/model.py` | Smoke test: U-Net on a real val batch on the GPU, shapes, peak memory, param counts |
| `python src/losses.py` | Smoke test: losses on hand-checked examples, gradient signs |
| `python src/train.py` | Smoke test: one training step on a real train batch (loss before/after, gradients, GPU memory) |
| `python src/overfit_batch.py` | Sanity check: memorize one train batch (300 steps, lr 1e-3, ~100 s); must print PASS |
| `python -m pytest -v` | Metric, model, loss and training-step tests (36 tests) |

## Code map

- `src/config.py`: all constants (paths, `SEED=42`, split ratios,
  `IMAGE_SIZE=256`, `MASK_THRESHOLD=127`, `BATCH_SIZE=8`, `NUM_WORKERS=2`,
  ImageNet `MEAN`/`STD`, `OUTPUTS_DIR`, `BASE_CHANNELS=64`,
  `LEARNING_RATE=1e-4`).
  New constants go here.
- `src/make_splits.py`: sorted IDs, shuffled with seed 42, split 800/100/100.
- `src/transforms.py`: `get_train_transforms()` (resize, flips, RandomRotate90,
  Affine, brightness/contrast, normalize) and `get_eval_transforms()`
  (resize + normalize).
- `src/dataset.py`: `KvasirSegDataset(split, transform)` returns image
  `(3, H, W)` float and mask `(1, H, W)` float in {0, 1};
  `get_dataloader(split)` picks the transforms and sets shuffle/drop_last
  for train only.
- `src/metrics.py`: `dice_score`, `iou_score` on binary `(B, 1, H, W)`
  tensors; computed per image, then averaged.
- `src/model.py`: `DoubleConv`, `Down`, `Up`, `UNet(in_channels=3,
  out_channels=1, base_channels=BASE_CHANNELS)`, `count_parameters`.
  `UNet.forward` uses named skips `x1..x5` (kept readable on purpose) and
  raises `ValueError` if H or W is not a multiple of 16.
- `src/viz.py`: `denormalize`, `overlay_mask`, `save_batch_overlay`.
- `src/losses.py`: `soft_dice_loss(logits, target, smooth=1.0)` (sigmoid
  inside, per-image, `1 - mean Dice`) and `BCEDiceLoss(bce_weight, dice_weight)`
  (`nn.Module`, BCE + soft Dice, both weights 1 by default).
- `src/train.py`: `train_step(model, images, masks, loss_fn, optimizer)`:
  `model.train()`, forward, loss, `zero_grad`, `backward`, `step`; returns
  the loss before the update as a float.
- `src/overfit_batch.py`: trains on one fixed batch, logs loss, Dice and mean
  background probability; `OVERFIT_LR = 1e-3` (at 1e-4 Dice reaches ~0.99
  fast but background probs stall near 0.2, so the loss stays ~0.6).
- `tests/test_metrics.py`: hand-computed examples, edge cases, batch averaging.
- `tests/test_losses.py`: hand-computed values (logits 0 -> 0.4 Dice loss,
  ln 2 BCE), edge cases, per-image mean, gradient signs.
- `tests/test_train.py`: `train_step` returns a float, changes every
  parameter, lowers the loss on a repeated batch (base 8, 32x32).
- `tests/test_model.py`: output shape (incl. non-square), size check,
  parameter count (31,037,633 at base 64), every parameter gets a gradient.
  Uses `base_channels=8` for speed.

## Decisions already made (do not re-litigate)

- Random split with seed 42, 80/10/10, committed in `data/splits/` (IDs only,
  no extension; image and mask share the same name).
- Input size 256×256 with plain `Resize` (aspect ratio is not preserved;
  `LongestMaxSize` + `PadIfNeeded` is a possible later experiment).
- Masks are JPGs with compression artifacts: threshold at 127 **before**
  augmentation; masks use nearest interpolation, so they stay binary.
- No hue augmentation: tissue color is diagnostic.
- Metrics are per-image means (mDice/mIoU). Both masks empty → 1.0.
  Metric functions take already binarized predictions; thresholding model
  output at 0.5 is the caller's job.
- Constants live in `config.py`; YAML/Hydra only if training configs grow.
- U-Net written from scratch (the goal is learning). A pretrained encoder
  (`segmentation_models_pytorch`, e.g. ResNet34) is a later comparison
  experiment, not a replacement.
- `BASE_CHANNELS = 64` (the user's choice, matches the paper, 31.0M params).
  32 (7.8M) is a possible later comparison.
- Upsampling with `ConvTranspose2d`, as in the paper. Switch to bilinear
  upsampling + conv only if predictions show checkerboard artifacts.
- The model returns logits, no sigmoid inside: `BCEWithLogitsLoss` applies it
  in a numerically stable way.
- Smoke tests under `if __name__ == "__main__":` stay in the modules as quick
  sanity checks; they never run on import.

## Status

- Day 1 (data and metrics): done, committed in `350c1e4`.
- Day 2 (U-Net model, `src/model.py`, `tests/test_model.py`): done.
  Measured: inference on a val batch of 8 at base 64 peaks at ~1.1 GB of
  GPU memory. Training (forward + backward + Adam) at batch 8 peaks at
  ~3.0 GB.

### Day 3 plan: training (`src/losses.py`, `src/train.py`)

1. `src/losses.py`: soft Dice loss on sigmoid probabilities, plus
   `BCEWithLogitsLoss`, combined as BCE + Dice. Smoke test and pytest tests.
2. One training step on one batch: forward → loss → `backward()` →
   optimizer `step()` (Adam). Explain gradients and the optimizer.
3. Overfit a single batch: loss should approach 0. Proves the model, loss
   and optimizer are wired correctly before a long run.
4. Measure training GPU memory at batch 8 and 16 (at base 64); decide
   `BATCH_SIZE`. If memory is tight: mixed precision (`torch.autocast`),
   smaller batch, or `BASE_CHANNELS = 32`.
5. `train_one_epoch()`: loop over the train loader with a tqdm progress bar;
   returns the mean loss.
6. `evaluate()`: val loss, mDice, mIoU (`model.eval()`, `torch.no_grad()`,
   sigmoid, threshold 0.5).
7. Full loop over epochs: per-epoch log line, save the best checkpoint by
   val mDice to `checkpoints/` (already in `.gitignore`). New constants
   (`LEARNING_RATE`, `NUM_EPOCHS`, `CHECKPOINTS_DIR`) go in `config.py`.
8. Learning-rate scheduler (e.g. `ReduceLROnPlateau`) and seeding for
   reproducibility. Revisit `LEARNING_RATE`: 1e-3 was stable and much faster
   than 1e-4 in the overfit check (step 3).
9. Run the real training; save loss/Dice curves to `outputs/`.

After Day 3 (README roadmap): test-split evaluation and prediction
visualizations.

Open suggestions, not yet acted on:
- `requirements.txt` lists `opencv-python`, while albumentations pulls in
  `opencv-python-headless`; the two can conflict.
