"""Tests for train_step, train_one_epoch and evaluate. Uses a tiny U-Net (base_channels=8) for speed."""

import math

import pytest
import torch
from torch import nn

from losses import BCEDiceLoss
from model import UNet
from train import train_step


def make_setup():
    torch.manual_seed(0)
    model = UNet(base_channels=8)
    images = torch.randn(2, 3, 32, 32)
    masks = (torch.rand(2, 1, 32, 32) > 0.5).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, images, masks, optimizer


def test_returns_a_float_loss():
    model, images, masks, optimizer = make_setup()
    loss = train_step(model, images, masks, BCEDiceLoss(), optimizer)
    assert isinstance(loss, float)
    assert loss > 0


def test_step_changes_every_parameter():
    model, images, masks, optimizer = make_setup()
    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, images, masks, BCEDiceLoss(), optimizer)
    for old, new in zip(before, model.parameters()):
        assert not torch.equal(old, new.detach())


def test_loss_goes_down_on_the_same_batch():
    model, images, masks, optimizer = make_setup()
    losses = [train_step(model, images, masks, BCEDiceLoss(), optimizer) for _ in range(5)]
    assert losses[-1] < losses[0]


def test_bf16_flag_is_ignored_on_cpu():
    # On the CPU the step runs in fp32 either way, so both give the same loss.
    losses = []
    for use_bf16 in (False, True):
        model, images, masks, optimizer = make_setup()
        losses.append(train_step(model, images, masks, BCEDiceLoss(), optimizer, use_bf16))
    assert losses[0] == losses[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast needs a CUDA GPU")
def test_bf16_step_on_gpu_learns():
    model, images, masks, optimizer = make_setup()
    # .cuda() moves the parameters in place, so the optimizer still tracks them.
    model, images, masks = model.cuda(), images.cuda(), masks.cuda()
    losses = [train_step(model, images, masks, BCEDiceLoss(), optimizer, use_bf16=True)
              for _ in range(5)]
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < losses[0]


def test_train_one_epoch_returns_mean_loss_and_learns():
    # A tiny fixed dataset: 4 images, batches of 2 -> 2 steps per epoch.
    from torch.utils.data import DataLoader, TensorDataset

    from train import train_one_epoch

    model, images, masks, optimizer = make_setup()
    images, masks = torch.cat([images, images]), torch.cat([masks, masks])
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    device = torch.device("cpu")

    epoch_losses = [train_one_epoch(model, loader, BCEDiceLoss(), optimizer, device)
                    for _ in range(3)]
    assert all(isinstance(loss, float) and math.isfinite(loss) for loss in epoch_losses)
    assert epoch_losses[-1] < epoch_losses[0]


class OracleModel(nn.Module):
    """Returns channel 0 of the input as confident logits: the test decides the prediction."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1] * 20


def test_evaluate_weights_scores_by_image_not_by_batch():
    from torch.utils.data import DataLoader, TensorDataset

    from train import evaluate

    # 5 images in batches of 2, 2, 1. Images 0-3 predict the mask exactly
    # (Dice 1), image 4 predicts its inverse (Dice 0).
    masks = (torch.rand(5, 1, 16, 16) > 0.5).float()
    masks[:, :, 0, 0] = 1  # every mask has at least one polyp pixel
    signs = torch.tensor([1, 1, 1, 1, -1.0]).view(5, 1, 1, 1)
    images = ((masks * 2 - 1) * signs).repeat(1, 3, 1, 1)
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)

    scores = evaluate(OracleModel(), loader, BCEDiceLoss(), torch.device("cpu"))
    # Per image: (1 + 1 + 1 + 1 + 0) / 5 = 0.8.
    # A plain mean of batch means would give (1 + 1 + 0) / 3 = 0.667.
    assert scores["dice"] == pytest.approx(0.8)
    assert scores["iou"] == pytest.approx(0.8)
    assert set(scores) == {"loss", "dice", "iou"}


def test_evaluate_does_not_train():
    from torch.utils.data import DataLoader, TensorDataset

    from train import evaluate

    model, images, masks, _ = make_setup()
    before = [p.detach().clone() for p in model.parameters()]
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    evaluate(model, loader, BCEDiceLoss(), torch.device("cpu"))

    assert not model.training  # left in eval mode
    for old, new in zip(before, model.parameters()):
        assert torch.equal(old, new.detach())
        assert new.grad is None  # no_grad: nothing was recorded


def test_fit_logs_every_epoch_and_saves_the_best(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset

    from train import fit

    model, images, masks, optimizer = make_setup()
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    checkpoint_path = tmp_path / "sub" / "best.pt"  # folder is created by fit

    history = fit(model, loader, loader, BCEDiceLoss(), optimizer,
                  torch.device("cpu"), num_epochs=3, checkpoint_path=checkpoint_path)

    assert [h["epoch"] for h in history] == [1, 2, 3]
    assert set(history[0]) == {"epoch", "lr", "train_loss", "val_loss", "val_dice",
                                "val_iou", "seconds"}

    # The file holds the epoch with the highest val Dice (the first one on ties).
    checkpoint = torch.load(checkpoint_path)
    best = max(history, key=lambda h: h["val_dice"])
    assert checkpoint["epoch"] == best["epoch"]
    assert checkpoint["val_dice"] == pytest.approx(best["val_dice"])

    # The saved weights load into a fresh model of the same shape.
    UNet(base_channels=8).load_state_dict(checkpoint["model_state"])


class FrozenOracle(OracleModel):
    """OracleModel with one parameter that never affects the output.

    Its val Dice is the same every epoch, i.e. a model that stopped improving.
    The parameter is only there because an optimizer needs something to hold.
    """

    def __init__(self) -> None:
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + 0 * self.unused


def test_scheduler_halves_lr_when_dice_stops_improving(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset

    from train import fit

    masks = (torch.rand(4, 1, 16, 16) > 0.5).float()
    images = (masks * 2 - 1).repeat(1, 3, 1, 1)
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    model = FrozenOracle()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=0
    )

    history = fit(model, loader, loader, BCEDiceLoss(), optimizer, torch.device("cpu"),
                  num_epochs=3, checkpoint_path=tmp_path / "best.pt", scheduler=scheduler)

    # Epoch 1 sets the best Dice. Epochs 2 and 3 do not beat it; with
    # patience=0 each of them halves the rate for the epoch after it.
    assert [h["lr"] for h in history] == pytest.approx([1e-3, 1e-3, 5e-4])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2.5e-4)


def test_seed_everything_makes_models_identical():
    from train import seed_everything

    seed_everything(123)
    first = UNet(base_channels=8)
    seed_everything(123)
    second = UNet(base_channels=8)
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)
