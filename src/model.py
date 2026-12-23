"""U-Net for binary polyp segmentation, written from scratch, and a pretrained variant."""

import torch
from torch import nn

from config import BASE_CHANNELS


class DoubleConv(nn.Module):
    """Two rounds of (3x3 conv -> BatchNorm -> ReLU): the basic U-Net block.

    Changes the number of channels (in_channels -> out_channels) but keeps
    the height and width the same, thanks to padding=1.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # bias=False: BatchNorm right after adds its own shift,
            # so a conv bias would be redundant.
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, H, W) -> (B, out_channels, H, W)."""
        return self.block(x)


class Down(nn.Module):
    """One encoder step: halve height and width, then DoubleConv.

    MaxPool2d(2) keeps the largest value of every 2x2 window, so the image
    shrinks by half while the strongest responses survive.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, H, W) -> (B, out_channels, H/2, W/2)."""
        return self.block(x)


class Up(nn.Module):
    """One decoder step: double height and width, join the skip, DoubleConv.

    The skip is the encoder output of the same size: it brings back the
    fine "where exactly" detail that was lost while shrinking.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # A learned upsampling: 2x2 kernel with stride 2 turns every pixel
        # into a 2x2 patch. It also halves the channels, so after joining
        # the skip (which has in_channels // 2 too) we are back to in_channels.
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W), skip: (B, C/2, 2H, 2W) -> (B, out_channels, 2H, 2W)."""
        x = self.up(x)
        # Stack along the channel axis (dim=1): C/2 + C/2 = C channels.
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net: four Down steps, four Up steps with skips, and a 1x1 output conv.

    Returns raw scores (logits), not probabilities: sigmoid is applied later,
    inside the loss during training and before thresholding at 0.5 at
    prediction time.
    """

    # Four Down steps halve the size 4 times: 2**4 = 16.
    SIZE_MULTIPLE = 16

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 base_channels: int = BASE_CHANNELS):
        super().__init__()
        c = base_channels  # short name: c, 2c, 4c, 8c, 16c

        # Encoder (left arm): channels double, size halves.
        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, 2 * c)
        self.down2 = Down(2 * c, 4 * c)
        self.down3 = Down(4 * c, 8 * c)
        self.down4 = Down(8 * c, 16 * c)  # bottom of the "U"

        # Decoder (right arm): the mirror image.
        self.up1 = Up(16 * c, 8 * c)
        self.up2 = Up(8 * c, 4 * c)
        self.up3 = Up(4 * c, 2 * c)
        self.up4 = Up(2 * c, c)

        # 1x1 conv: a per-pixel vote that turns c channels into 1 score.
        self.outc = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, H, W) -> logits (B, out_channels, H, W)."""
        height, width = x.shape[-2:]
        if height % self.SIZE_MULTIPLE or width % self.SIZE_MULTIPLE:
            # Otherwise sizes get rounded down on the way down and torch.cat
            # fails on the way up with a much less readable error.
            raise ValueError(
                f"Height and width must be multiples of {self.SIZE_MULTIPLE}, "
                f"got {height}x{width}"
            )

        # Going down: keep every output, they are the skips.
        x1 = self.inc(x)       # (B, c,   H,    W)
        x2 = self.down1(x1)    # (B, 2c,  H/2,  W/2)
        x3 = self.down2(x2)    # (B, 4c,  H/4,  W/4)
        x4 = self.down3(x3)    # (B, 8c,  H/8,  W/8)
        x5 = self.down4(x4)    # (B, 16c, H/16, W/16)

        # Going up: each step takes the skip of the same size.
        x = self.up1(x5, x4)   # (B, 8c, H/8, W/8)
        x = self.up2(x, x3)    # (B, 4c, H/4, W/4)
        x = self.up3(x, x2)    # (B, 2c, H/2, W/2)
        x = self.up4(x, x1)    # (B, c,  H,   W)

        return self.outc(x)    # (B, out_channels, H, W)


MODEL_NAMES = ("unet", "resnet34")


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create a model by name. Both take (B, 3, H, W) and return logits (B, 1, H, W).

    "unet":     our U-Net from scratch; every weight starts random.
    "resnet34": a U-Net whose downsampling half (the encoder) is a ResNet34
                that already learned to classify 1.2 million ImageNet photos.
                Its upsampling half (the decoder) still starts random.

    pretrained=False skips the ImageNet weights, so every weight starts random.
    Use it to measure what the ImageNet weights bring, or when a checkpoint is
    loaded right after, which overwrites every weight anyway.
    """
    if name == "unet":
        return UNet()
    if name == "resnet34":
        # Imported here: slow to import, and only this model needs it.
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,  # one logit per pixel, no sigmoid, like our UNet
        )
    raise ValueError(f"Unknown model {name!r}, expected one of {MODEL_NAMES}")


def load_model(checkpoint: dict, device: torch.device) -> nn.Module:
    """Rebuild the model a training checkpoint was saved from, with its weights."""
    # Checkpoints from before the second model existed have no "model_name".
    model = build_model(checkpoint.get("model_name", "unet"), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (the numbers the model learns)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Smoke test: python src/model.py
    # Imported here, not at the top: only this test needs the dataset.
    from dataset import get_dataloader

    torch.manual_seed(0)

    # GPU if there is one, otherwise CPU: the same code runs on both.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # One real batch of polyp images (val split: no random augmentation).
    images, masks = next(iter(get_dataloader("val")))

    # Model and data must live on the same device.
    model = UNet().to(device)
    images = images.to(device)

    # eval(): BatchNorm uses its stored statistics instead of the batch's.
    # no_grad(): we are not training, so skip the bookkeeping needed for
    # learning; it saves memory and time.
    model.eval()
    with torch.no_grad():
        logits = model(images)
    probs = torch.sigmoid(logits)  # what the loss/prediction code will do
    preds = (probs > 0.5).float()  # binary mask, like the metrics expect

    print(f"images {tuple(images.shape)} on {images.device}")
    print(f"masks  {tuple(masks.shape)} (ground truth, same shape as logits)")
    print(f"logits {tuple(logits.shape)} on {logits.device}  "
          f"min={logits.min():.2f} max={logits.max():.2f}")
    print(f"sigmoid(logits) -> min={probs.min():.2f} max={probs.max():.2f} "
          f"(probabilities, always between 0 and 1)")
    print(f"predicted polyp pixels: {preds.mean():.1%} "
          f"(true: {masks.mean():.1%}), untrained model -> meaningless")

    if device.type == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

    print(f"base_channels={BASE_CHANNELS} (from config): {count_parameters(model):,} params")
    for c in (32, 64):
        print(f"  for comparison, base_channels={c}: "
              f"{count_parameters(UNet(base_channels=c)):,} params")

    # A size that is not a multiple of 16 must give a clear error.
    try:
        model(torch.randn(1, 3, 250, 250, device=device))
    except ValueError as error:
        print(f"250x250 input -> ValueError: {error}")
