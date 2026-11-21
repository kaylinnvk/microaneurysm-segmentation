import torch

from src.models.patch_unet import PatchUNet, WeightedBCEDiceLoss


def test_patch_unet_output_and_gradients():
    model = PatchUNet(channels=(8, 16, 32))
    inputs = torch.rand(2, 3, 64, 64)
    logits = model(inputs)
    assert logits.shape == (2, 1, 64, 64)
    logits.mean().backward()
    assert model.output.weight.grad is not None


def test_loss_is_finite_for_empty_masks_and_valid_mask():
    criterion = WeightedBCEDiceLoss(positive_weight=4)
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    valid = torch.ones_like(target)
    valid[:, :, :2] = 0
    loss = criterion(logits, target, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_loss_empty_target_exact_dice_term_is_zero():
    criterion = WeightedBCEDiceLoss(bce_weight=0, dice_weight=1)
    logits = torch.full((1, 1, 4, 4), -100.0)
    assert criterion(logits, torch.zeros_like(logits)).item() == 0
