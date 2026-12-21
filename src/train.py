"""Training: one optimization step for now; the full loop comes later."""

import torch
from torch import nn

from config import LEARNING_RATE, USE_BF16


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    use_bf16: bool = USE_BF16,
) -> float:
    """One optimization step on one batch. Returns the loss before the update.

    The four lines every PyTorch training loop is built on:
    forward -> loss -> backward -> step.

    use_bf16: run the forward pass in bf16 mixed precision. Only takes effect
    on a CUDA GPU; on the CPU the step always runs in fp32.
    """
    # train(): BatchNorm uses the current batch's statistics (and updates
    # its running averages). The opposite of the model.eval() used for inference.
    model.train()

    # 1. Forward: the model makes its prediction. PyTorch records every
    #    operation along the way, so it can trace the loss back later.
    #    Inside autocast, convolutions run in bf16 (half the memory, faster
    #    on the GPU); the weights themselves stay fp32.
    bf16 = use_bf16 and images.device.type == "cuda"
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(images)

    # 2. Loss: one number that says how wrong the prediction is.
    #    Computed in fp32, outside autocast: it sums over many pixels,
    #    where bf16's ~3 significant digits would lose precision.
    loss = loss_fn(logits.float(), masks)

    # 3. Backward (runs in the same precision as the forward pass):
    #    compute the gradient of the loss with respect to every
    #    parameter and store it in param.grad. Gradients add up across
    #    backward() calls, so the old ones are cleared first.
    optimizer.zero_grad()
    loss.backward()

    # 4. Step: the optimizer nudges every parameter against its gradient,
    #    so that the loss gets a little smaller.
    optimizer.step()

    # .item(): plain Python number, detached from the recorded graph.
    return loss.item()


if __name__ == "__main__":
    # Smoke test: python src/train.py
    # One training step on one real batch, and what it changed.
    from dataset import get_dataloader
    from losses import BCEDiceLoss
    from model import UNet

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | bf16: {USE_BF16 and device.type == 'cuda'}")

    images, masks = next(iter(get_dataloader("train")))
    images, masks = images.to(device), masks.to(device)
    print(f"batch: images {tuple(images.shape)}, masks {tuple(masks.shape)}")

    model = UNet().to(device)
    loss_fn = BCEDiceLoss()
    # Adam gets the list of parameters it is allowed to change.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Watch one parameter tensor: the very first conv layer's weights.
    name, watched = next(iter(model.named_parameters()))
    before = watched.detach().clone()
    print(f"\nwatching '{name}' {tuple(watched.shape)}")
    print(f"  grad before the step: {watched.grad}  (nothing computed yet)")

    loss_before = train_step(model, images, masks, loss_fn, optimizer)

    # After the step: gradients are still stored, parameters have moved.
    grads = [p.grad for p in model.parameters()]
    n_with_grad = sum(g is not None for g in grads)
    grad_norm = torch.sqrt(sum((g ** 2).sum() for g in grads if g is not None))
    change = (watched.detach() - before).abs()
    print(f"  grad after the step:  shape {tuple(watched.grad.shape)}, "
          f"mean |grad| = {watched.grad.abs().mean():.2e}")
    print(f"  weights changed by:   mean {change.mean():.2e}, max {change.max():.2e} "
          f"(lr = {LEARNING_RATE:.0e})")
    print(f"\nparameter tensors with a gradient: {n_with_grad}/{len(grads)}")
    print(f"total gradient norm: {grad_norm:.3f}")

    # Same batch again, no update: did that one step help?
    with torch.no_grad():
        loss_after = loss_fn(model(images), masks).item()
    print(f"\nloss before the step: {loss_before:.4f}")
    print(f"loss after the step:  {loss_after:.4f}  "
          f"({'lower' if loss_after < loss_before else 'NOT lower'}, same batch)")

    if device.type == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB "
              f"(batch {images.shape[0]}, training)")
