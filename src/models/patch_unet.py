"""Configurable GroupNorm U-Net for original-resolution RGB patches."""

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int, maximum: int) -> int:
    return next(group for group in range(min(channels, maximum), 0, -1)
                if channels % group == 0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels, groups), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels, groups), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class PatchUNet(nn.Module):
    """U-Net producing one-channel logits; defaults target 256px patches."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        channels: tuple[int, ...] = (16, 32, 64, 128),
        norm_groups: int = 8,
    ):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or norm_groups <= 0:
            raise ValueError("Channel and normalization counts must be positive")
        if len(channels) < 2 or any(c <= 0 for c in channels):
            raise ValueError("channels must contain at least two positive widths")
        self.config = {
            "in_channels": in_channels, "out_channels": out_channels,
            "channels": tuple(channels), "norm_groups": norm_groups,
        }
        self.encoders = nn.ModuleList()
        current = in_channels
        for width in channels:
            self.encoders.append(ConvBlock(current, width, norm_groups))
            current = width
        self.pool = nn.MaxPool2d(2)
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in reversed(channels[:-1]):
            self.ups.append(nn.ConvTranspose2d(current, width, 2, stride=2))
            self.decoders.append(ConvBlock(width * 2, width, norm_groups))
            current = width
        self.output = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.config["in_channels"]:
            raise ValueError("Input must have shape [B,in_channels,H,W]")
        features = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            features.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(features)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.output(x)


class WeightedBCEDiceLoss(nn.Module):
    """Positive-weighted BCE plus soft Dice; empty/empty Dice loss is zero."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0,
                 positive_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        if min(bce_weight, dice_weight) < 0 or positive_weight <= 0 or smooth <= 0:
            raise ValueError("Loss weights must be nonnegative; positive_weight and smooth positive")
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.register_buffer("positive_weight", torch.tensor(float(positive_weight)))
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError("logits and target must have matching shapes")
        target = target.to(dtype=logits.dtype)
        valid = torch.ones_like(target) if valid_mask is None else valid_mask.to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.positive_weight.to(logits), reduction="none"
        )
        bce = (bce * valid).sum() / valid.sum().clamp_min(1)
        probs = torch.sigmoid(logits) * valid
        masked_target = target * valid
        intersection = (probs * masked_target).sum()
        denominator = probs.sum() + masked_target.sum()
        dice_loss = 1 - (2 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice_loss
