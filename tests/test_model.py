"""Tests for the U-Net: output shape, input size check, size and wiring.

Most tests use a tiny model (base_channels=8): the architecture is the same,
only narrower, so they run fast on the CPU.
"""

import pytest
import torch

from model import MODEL_NAMES, UNet, build_model, count_parameters, load_model

TINY = 8  # base_channels for fast tests


@pytest.mark.parametrize(
    "batch, height, width",
    [
        (2, 256, 256),  # the size we train on
        (1, 64, 64),    # smallest-ish multiple of 16, batch of one
        (3, 128, 96),   # not square: height and width are handled separately
    ],
)
def test_output_shape(batch, height, width):
    model = UNet(base_channels=TINY)
    x = torch.randn(batch, 3, height, width)
    # One logit per pixel: (B, 1, H, W), the same shape as the masks.
    assert model(x).shape == (batch, 1, height, width)


@pytest.mark.parametrize("height, width", [(250, 256), (256, 250), (100, 100)])
def test_rejects_size_not_multiple_of_16(height, width):
    model = UNet(base_channels=TINY)
    with pytest.raises(ValueError, match="multiples of 16"):
        model(torch.randn(1, 3, height, width))


def test_parameter_count_matches_original_unet():
    # 31,037,633 = the original U-Net (base 64) with a 1-channel output.
    # If this changes, a layer was added, removed or resized by accident.
    assert count_parameters(UNet(base_channels=64)) == 31_037_633


def test_every_layer_gets_a_gradient():
    # If a layer were created in __init__ but forgotten in forward(), it
    # would never learn: its gradient would stay None. This catches that.
    torch.manual_seed(0)
    model = UNet(base_channels=TINY)
    model(torch.randn(2, 3, 64, 64)).mean().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []


# --- Choosing a model by name -------------------------------------------------
# pretrained=False everywhere: the tests must not download anything.

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_returns_one_logit_per_pixel(name):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.randn(1, 3, 64, 64))
    assert logits.shape == (1, 1, 64, 64)
    assert logits.min() < 0 or logits.max() > 1  # logits, not probabilities


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("resnet999")


def test_load_model_rebuilds_the_saved_model():
    model = build_model("resnet34", pretrained=False).eval()
    checkpoint = {"model_name": "resnet34", "model_state": model.state_dict()}
    loaded = load_model(checkpoint, torch.device("cpu")).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))


def test_old_checkpoints_without_a_name_are_unets():
    checkpoint = {"model_state": build_model("unet").state_dict()}
    assert isinstance(load_model(checkpoint, torch.device("cpu")), UNet)
