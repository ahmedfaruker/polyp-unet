"""Tests for one training step. Uses a tiny U-Net (base_channels=8) for speed."""

import torch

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
