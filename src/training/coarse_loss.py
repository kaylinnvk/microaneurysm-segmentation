"""Padding-aware loss for the coarse U-Net."""

import torch.nn.functional as F


def masked_loss(logits, targets, valid, positive_weight=100.0):
    """Mean per-image weighted BCE plus soft Dice, excluding padding."""
    logits = logits.float()
    targets = targets.float()
    valid = valid.float()

    if logits.shape != targets.shape or logits.shape != valid.shape:
        raise ValueError(
            "Logits, targets and valid_mask must have equal shapes."
        )

    dims = (1, 2, 3)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=logits.new_tensor(positive_weight),
    )
    bce = (
        (bce * valid).sum(dims)
        / valid.sum(dims).clamp_min(1)
    )

    probs = logits.sigmoid()
    intersection = (probs * targets * valid).sum(dims)
    denominator = ((probs + targets) * valid).sum(dims)
    dice_loss = 1 - (2 * intersection + 1) / (denominator + 1)

    return (bce + dice_loss).mean()