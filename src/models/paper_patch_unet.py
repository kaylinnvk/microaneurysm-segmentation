"""Atada et al.'s customized U-Net for 256×256 RGB patches."""

import torch
from torch import nn


_NEGATIVE_SLOPE = 0.01


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1),
        nn.LeakyReLU(negative_slope=_NEGATIVE_SLOPE),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1),
        nn.LeakyReLU(negative_slope=_NEGATIVE_SLOPE),
    )


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2, bias=True,
        )
        self.convolutions = _conv_block(2 * out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError("Upsampled feature and encoder skip must have the same spatial shape")
        return self.convolutions(torch.cat((skip, x), dim=1))


class PaperPatchUNet(nn.Module):
    """Map [B, 3, 256, 256] RGB patches to same-size RGB probabilities.

    Implementation choices beyond the published layer tables are LeakyReLU
    slope 0.01 and BatchNorm epsilon 1e-5 and momentum 0.1. Convolutions
    followed by BatchNorm omit bias. The transposed convolutions and output
    head use bias.

    The 3×3 weights use Kaiming normal initialization (fan-in, LeakyReLU).
    Upsampling and output weights use Xavier uniform. Biases start at zero
    and BatchNorm scales start at one.
    """

    def __init__(self):
        super().__init__()
        self.encoder1 = _conv_block(3, 32)
        self.encoder2 = _conv_block(32, 64)
        self.encoder3 = _conv_block(64, 128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = _conv_block(128, 256)

        self.decoder3 = _DecoderBlock(256, 128)
        self.decoder2 = _DecoderBlock(128, 64)
        self.decoder1 = _DecoderBlock(64, 32)
        self.output = nn.Conv2d(32, 3, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(layer: nn.Module) -> None:
        if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
            nn.init.kaiming_normal_(
                layer.weight, a=_NEGATIVE_SLOPE, mode="fan_in", nonlinearity="leaky_relu",
            )
        elif isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 256, 256):
            raise ValueError(f"Expected input shape [B, 3, 256, 256], got {tuple(x.shape)}")

        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        x = self.bottleneck(self.pool(skip3))
        x = self.decoder3(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)
        return self.sigmoid(self.output(x))
