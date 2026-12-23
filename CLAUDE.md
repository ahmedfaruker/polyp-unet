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
- Layout: `src/` holds the modules, `scripts/` the programs to run. Modules
  import each other flatly (`from config import ...`). Every script adds
  `src/` to `sys.path` at its top; `pyproject.toml` does it for pytest
  (`pythonpath = ["src", "scripts"]`). So a script must not share its name
  with a module.
- OpenCV: only `opencv-python-headless` (albumentations needs it); adding
  `opencv-python` would conflict, both install the same `cv2` folder.
- With `num_workers > 0`, Windows re-imports the script in every worker, so
  every entry point needs an `if __name__ == "__main__":` guard.

## Commands

| Command | Purpose |
|---------|---------|
| `python scripts/make_splits.py` | Regenerate `data/splits/*.txt` (deterministic) |
| `python src/dataset.py` | Smoke test: one batch per split, shapes and ranges; workers augment independently; same seed gives the same batch |
| `python src/metrics.py` | Smoke test: Dice/IoU on hand-checked examples |
| `python src/viz.py` | Save an augmented train batch to `outputs/batch_overlay.png` |
| `python src/model.py` | Smoke test: U-Net on a real val batch on the GPU, shapes, peak memory, param counts |
| `python src/losses.py` | Smoke test: losses on hand-checked examples, gradient signs |
| `python scripts/train.py --name NAME [--epochs N] [--model unet\|resnet34] [--no-pretrained] [--lr X] [--image-size N]` | Train (default `NUM_EPOCHS`, ~19 min): best val-mDice weights to `checkpoints/NAME.pt`, history and curves to `outputs/NAME/`; `--name try --epochs 3` is a ~1 min check |
| `python scripts/overfit_batch.py` | Sanity check: memorize one train batch (300 steps, lr 1e-3, ~60 s with bf16); must print PASS |
| `python scripts/measure_memory.py` | Training-step GPU memory and speed: fp32 vs bf16, batch 8 and 16 (~2.5 min) |
| `python scripts/analyze_errors.py --name NAME` | Error analysis of `checkpoints/NAME.pt` on val: scores by polyp size; `val_worst.png`, `val_median.png`, `val_scores.csv` in `outputs/NAME/` |
| `python scripts/score_test_split.py --name resnet34_352` | Final score of the finished model on the test split, with 95% intervals; `test_scores.csv` in `outputs/NAME/`. Run once |
| `python scripts/predict.py IMAGE [--name NAME]` | Mark the polyp in any image file with the final model; writes `outputs/predictions/IMAGE.png` (ignored by git) |
| `python -m pytest -v` | Metric, model, loss, training, transform and error-analysis tests (59 tests) |

## Code map

- `src/config.py`: all constants (paths, `SEED=42`, split ratios,
  `IMAGE_SIZE=256`, `MASK_THRESHOLD=127`, `BATCH_SIZE=8`, `NUM_WORKERS=2`,
  ImageNet `MEAN`/`STD`, `OUTPUTS_DIR`, `BASE_CHANNELS=64`,
  `LEARNING_RATE=1e-3`, `USE_BF16=True`, `CHECKPOINTS_DIR`,
  `FINAL_RUN="resnet34_352"`, `NUM_EPOCHS=50`,
  `LR_PATIENCE=5`, `LR_FACTOR=0.5`, `MIN_LR=1e-6`).
  New constants go here.
- `scripts/make_splits.py`: sorted IDs, shuffled with seed 42, split 800/100/100.
- `src/transforms.py`: `get_train_transforms()` (resize, flips, RandomRotate90,
  Affine, brightness/contrast, normalize) and `get_eval_transforms()`
  (resize + normalize).
- `src/dataset.py`: `KvasirSegDataset(split, transform)` returns image
  `(3, H, W)` float and mask `(1, H, W)` float in {0, 1};
  `get_dataloader(split)` picks the transforms and sets shuffle/drop_last
  for train only, `persistent_workers` when `num_workers > 0` (saves ~5.5 s
  of worker start-up per loader per epoch on Windows), and
  `worker_init_fn=seed_worker_augmentations`: albumentations has its own RNG,
  which every Windows worker received in the same state (the 2 workers applied
  identical augmentations, and torch seeding had no effect); each worker now
  reseeds the pipeline from `torch.initial_seed()`. The main-process pipeline
  is seeded from torch too.
- `src/metrics.py`: `dice_score`, `iou_score` on binary `(B, 1, H, W)`
  tensors; computed per image, then averaged.
- `src/model.py`: `DoubleConv`, `Down`, `Up`, `UNet(in_channels=3,
  out_channels=1, base_channels=BASE_CHANNELS)`, `count_parameters`.
  `build_model(name, pretrained=True)`: `unet` (ours) or `resnet34`
  (`smp.Unet`, ImageNet encoder); `load_model(checkpoint, device)` rebuilds the
  right one from `model_name` in the checkpoint (missing = `unet`).
  `UNet.forward` uses named skips `x1..x5` (kept readable on purpose) and
  raises `ValueError` if H or W is not a multiple of 16.
- `src/viz.py`: `denormalize`, `overlay_mask`, `save_batch_overlay`,
  `save_error_grid` (green found, blue missed, yellow false alarm),
  `plot_history(history, path)`: three panels (train/val loss, val mDice/mIoU
  with the best epoch marked, learning rate on a log scale with one tick per
  rate used). Colors: blue `#257de0`, orange `#f47230` (colorblind-safe pair).
- `src/losses.py`: `soft_dice_loss(logits, target, smooth=1.0)` (sigmoid
  inside, per-image, `1 - mean Dice`) and `BCEDiceLoss(bce_weight, dice_weight)`
  (`nn.Module`, BCE + soft Dice, both weights 1 by default).
- `src/training.py`: `train_step(model, images, masks, loss_fn, optimizer,
  use_bf16=USE_BF16)`: `model.train()`, forward under bf16 `torch.autocast`
  (CUDA only), loss in fp32 (`logits.float()`), `zero_grad`, `backward`,
  `step`; returns the loss before the update as a float.
  `train_one_epoch(model, loader, loss_fn, optimizer, device, use_bf16)`:
  tqdm bar with the live batch loss, `non_blocking` copies to the GPU,
  returns the mean batch loss.
  `evaluate(model, loader, loss_fn, device, use_bf16)`: `@torch.no_grad()`,
  `model.eval()`, same bf16 autocast, sigmoid > 0.5; returns
  `{"loss", "dice", "iou"}` as per-image means (batch means x batch size).
  `fit(model, train_loader, val_loader, loss_fn, optimizer, device,
  num_epochs, checkpoint_path, scheduler=None, use_bf16, model_name)`: per-epoch log
  line (with lr), steps the scheduler on val mDice, saves
  `{epoch, model_name, image_size, model_state, val_loss, val_dice, val_iou}` whenever val mDice
  improves, returns the history (list of dicts incl. `lr`) for plotting.
  `seed_everything(seed)`: Python, NumPy and torch (CPU + GPU) RNGs.
- `scripts/train.py`: `--name`, `--epochs`, `--model`, `--no-pretrained` (resnet34 only), `--lr`, `--image-size` (multiple of 32); `seed_everything(SEED)`, Adam +
  `ReduceLROnPlateau(mode="max")`, `fit` on a fresh UNet, writes the history
  and curves, then reloads the checkpoint into a new model and re-scores val.
- `scripts/overfit_batch.py`: trains on one fixed batch, logs loss, Dice and mean
  background probability; `OVERFIT_LR = 1e-3` (at 1e-4 Dice reaches ~0.99
  fast but background probs stall near 0.2, so the loss stays ~0.6).
- `scripts/measure_memory.py`: a few timed `train_step`s per batch size; prints
  peak allocated/reserved memory, ms per step, img/s, epoch GPU time.
- `scripts/analyze_errors.py`: `predict(model, loader, device)`, `score_image(pred,
  mask)` (Dice, IoU, precision, recall, true/predicted area %); `main()` runs
  on val only.
- `scripts/score_test_split.py`: `score_split(checkpoint, split, device)` (reuses
  `predict` and `score_image`), `bootstrap_interval(values)` (95% interval of
  the mean), `main()` runs on test only. Kept separate from `analyze_errors.py`
  because the jobs differ (the user's choice).
- `scripts/predict.py`: `read_image`/`save_image` (through bytes: `cv2.imread`
  fails on Windows paths with Turkish letters), `predict_mask(model, image,
  image_size, device)` (logits resized to the original size, then threshold),
  drawn by `viz.mark_polyp`. Checked: val mDice 0.909 at original size. All
  training images contain a polyp, so it false-alarms without one: marked
  something in 11 of 27 polyp-free crops of val images.
- `tests/test_predict.py`: mask size and place with a fake model, marking,
  Turkish path round trip, non-image file.
- `tests/test_score_test_split.py`: bootstrap interval against known cases.
- `tests/test_analyze_errors.py`: `score_image` by hand, empty prediction.
- `tests/test_transforms.py`: shapes, binary masks, mask stays aligned with the
  image.
- `tests/test_metrics.py`: hand-computed examples, edge cases, batch averaging.
- `tests/test_losses.py`: hand-computed values (logits 0 -> 0.4 Dice loss,
  ln 2 BCE), edge cases, per-image mean, gradient signs.
- `tests/test_training.py`: `train_step` returns a float, changes every
  parameter, lowers the loss on a repeated batch (base 8, 32x32); bf16 flag is
  a no-op on the CPU; bf16 step on the GPU stays finite and learns (skipped
  without CUDA); `train_one_epoch` on a tiny in-memory loader returns a
  finite float and lowers the loss over 3 epochs; `evaluate` weights scores
  by image, not by batch (oracle model, batches 2+2+1: 0.8, not 0.667), leaves
  the model in eval mode with unchanged parameters and no gradients; `fit`
  returns one history entry per epoch and saves the best-Dice epoch to a
  `tmp_path` checkpoint that loads into a fresh UNet; with `ReduceLROnPlateau`
  (patience 0) on a model whose Dice never changes, the logged lr goes
  1e-3, 1e-3, 5e-4; `seed_everything` makes two UNets identical.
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
- bf16 mixed precision (`USE_BF16 = True`) with `BATCH_SIZE = 8`: 1.75x faster
  than fp32, half the memory. fp32 batch 16 does not fit (spills into shared
  RAM, 18x slower). bf16 batch 16 is no faster than 8 (GPU already saturated);
  it is a possible later comparison for quality, not speed.
- Upsampling with `ConvTranspose2d`, as in the paper. Switch to bilinear
  upsampling + conv only if predictions show checkerboard artifacts.
- The model returns logits, no sigmoid inside: `BCEWithLogitsLoss` applies it
  in a numerically stable way.
- Seeding: `seed_everything(SEED)` without `torch.use_deterministic_algorithms`
  (that would slow training down); runs match closely, not bit for bit.
- Error analysis and every choice between models use val. The test split is
  scored once, at the end, with the final model.
- Every training run has a name (`--name`, required), so a quick try cannot
  overwrite a real run. The first full run is `baseline`. `outputs/try/` is
  ignored by git.
- Smoke tests under `if __name__ == "__main__":` stay in the modules as quick
  sanity checks; they never run on import.

## Status

- Day 1 (data and metrics): done, committed in `350c1e4`.
- Day 2 (U-Net model, `src/model.py`, `tests/test_model.py`): done.
  Measured: inference on a val batch of 8 at base 64 peaks at ~1.1 GB of
  GPU memory.
- Day 3 (training): done. First full run (50 epochs, seed 42, bf16, batch 8,
  lr 1e-3, 19 min): best epoch 46, val mDice 0.8105, mIoU 0.7189
  (run `baseline`).
  lr halved once (epoch 42); after that val mDice settled at ~0.80-0.81 and
  stopped swinging. Train and val loss tracked each other until ~epoch 40,
  then train kept falling (0.35) while val flattened (~0.44): an early sign of
  memorization. Val mDice swung up to +-0.05 between epochs at lr 1e-3
  (100 val images: one image is 1% of the mean). Epoch time crept from 20 s to
  24 s (likely laptop GPU heat). Val is optimistic (the best epoch was chosen
  on it); the test split gives the honest number.

### Error analysis of the first model (val, done)

- Large polyps are the problem: mDice small 0.806, medium 0.885, large
  (22-72% of the image) 0.738 with precision 0.97 but recall 0.65. The model
  finds part of a large polyp and calls the rest background.
- 78% of the wrong pixels are missed polyp, 84% of those lie in large polyps.
  The model is confident there (66% have probability < 0.1); lowering the
  threshold to 0.2 only gives 0.817 and hurts small polyps, so 0.5 stays.
- Glare is not a main cause of false alarms (5% of false-alarm pixels are very
  bright, 3.5% of correct background). False alarms are mostly rounded folds.
- Only 21% of train polyps are this large. Candidate fixes: stronger zoom
  augmentation (tried, failed, see below), then a pretrained encoder.

### Zoom experiment (run `zoom`, done, reverted)

- Only change from `baseline`: Affine `scale` (0.9, 1.1) -> (0.9, 2.0) with
  `keep_ratio=True`. Result: val mDice 0.6758 (best epoch 50, still rising);
  small 0.612, medium 0.781, large 0.632 with recall 0.538. Worse everywhere.
- Underfitting, not overfitting: un-augmented train mDice 0.677 (baseline
  0.863). The harder task learned slowly, and `ReduceLROnPlateau` on the noisy
  val mDice halved the lr at epochs 18 and 25 (baseline: 42). So the comparison
  mixes zoom with a much lower lr.
- Design flaw: the zoom came after `Resize(256)`, so zoomed images were blurry.
  If retried: zoom before the resize, a milder range, and an lr schedule that
  does not depend on val noise (e.g. cosine), for the baseline too.

### Pretrained encoder (run `resnet34`, done)

- `python scripts/train.py --name resnet34 --model resnet34 --lr 1e-4`: 6.7 min
  (~8 s per epoch), 24.4M params, 21.3M of them pretrained. lr chosen with
  3-epoch tries (val mDice 0.799 at 1e-3, 0.834 at 1e-4).
- Best epoch 32: val mDice 0.8969, mIoU 0.8396. Paired per-image gain over
  `baseline` +0.086 (bootstrap 95% CI 0.062 to 0.112); 60 images better by more
  than 0.02, 2 worse.
- By size: small 0.906, medium 0.950, large 0.834 (precision 0.951, recall
  0.800). 6 images have Dice < 0.5 (baseline 9), 5 of them large. Large polyps
  were already at 0.844 after 3 epochs: longer training helped small and medium
  polyps, not large ones.
- Overfits: train loss 0.09, val loss flat at ~0.27-0.35 from epoch 15 on.
  Val mDice stays at 0.88-0.90 from epoch 31 on: more epochs are unlikely to help.
- Differs from `baseline` in three things: ImageNet weights, architecture, lr.

### No-weights control (run `resnet34_scratch`, done)

- `python scripts/train.py --name resnet34_scratch --model resnet34 --no-pretrained --lr 1e-4`.
  Same network, lr, seed; only the encoder's starting weights differ (checked:
  decoder weights and RNG state are identical at the start).
- Best epoch 32: val mDice 0.8304, mIoU 0.7520, 6.4 min. By size: small 0.801,
  medium 0.886, large 0.803. Last 10 epochs ~0.82: levelled off, though the lr
  was already cut to 1.3e-5 by then.
- Paired gains (bootstrap 95% CI): ImageNet weights +0.067 (0.035 to 0.103),
  small +0.105, medium +0.064, large +0.031 (CI includes 0). Architecture + lr
  +0.020 (-0.009 to 0.046, not clear), but large +0.065 (0.034 to 0.098).
- Limits: one seed per run; lr 1e-4 was tuned only for the pretrained network.

### Larger input (run `resnet34_352`, done)

- `python scripts/train.py --name resnet34_352 --model resnet34 --lr 1e-4 --image-size 352`.
  Only change from `resnet34`: input 352 instead of 256 (352 is common in the
  polyp literature). `analyze_errors.py` reads the size from the checkpoint
  (missing = 256).
- Scores at 256 and 352 are comparable: `resnet34` gets 0.8971 / 0.8977 / 0.8984
  against val masks at 256 / 352 / original resolution.
- Best epoch 35: val mDice 0.9077, mIoU 0.8528, 10.6 min, ~1.4 GB GPU memory.
  By size: small 0.924, medium 0.949, large 0.849 (precision 0.959, recall
  0.814). 3 images have Dice < 0.5 (256: 6), all large.
- Paired gain over `resnet34` +0.011 (bootstrap 95% CI -0.007 to 0.032): not
  confirmed. One image (0.20 -> 0.90) gives most of it, +0.004 without it. In
  favor: the mean val mDice of epochs 31-50 is 0.901 vs 0.888.
- The large-polyp failure is not a lack of detail: the model still finds the
  prominent part and calls the flat rest background.
- **Chosen by the user as the final model.**

### Test-split evaluation (`resnet34_352`, done, run once by the user)

- mDice 0.9083 (95% interval 0.878 to 0.933), mIoU 0.8533 (0.818 to 0.884),
  precision 0.911, recall 0.926; 3 images with Dice < 0.5. Val: 0.9077, 0.8528.
- By size (thirds of test): small 0.881, medium 0.919, large 0.925. The large-
  polyp weakness of val did not show here; the low scores are mostly false
  alarms on small and medium polyps. Groups of 33 images are small.
- The test split is now used: no model or setting may be chosen from these
  results. A new experiment is judged on val, and a new test score would no
  longer be fully independent.
- Limitation: no patient IDs, so the split is per image. Thumbnail comparison:
  test `cju772304yw5t0818vbw8kkjf` has a near-identical twin in train
  (`cju76lsehyia10987u54vn8rb`), val `cju7avvi51iox0817ym55y6tt` too
  (`cju5fydrud94708507vo6oy21`). The split stays. Without the twin, test mDice is 0.9079.
