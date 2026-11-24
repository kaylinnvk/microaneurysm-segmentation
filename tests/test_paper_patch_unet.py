from io import BytesIO

import pytest
import torch
from torch import nn

from src.models.paper_patch_unet import PaperPatchUNet


def test_paper_patch_unet_layer_configuration():
    model = PaperPatchUNet()
    blocks = (
        (model.encoder1, 3, 32),
        (model.encoder2, 32, 64),
        (model.encoder3, 64, 128),
        (model.bottleneck, 128, 256),
        (model.decoder3.convolutions, 256, 128),
        (model.decoder2.convolutions, 128, 64),
        (model.decoder1.convolutions, 64, 32),
    )
    for block, in_channels, out_channels in blocks:
        assert tuple(type(layer) for layer in block) == (
            nn.Conv2d, nn.BatchNorm2d, nn.LeakyReLU,
            nn.Conv2d, nn.BatchNorm2d, nn.LeakyReLU,
        )
        for conv, channels in ((block[0], in_channels), (block[3], out_channels)):
            assert (conv.in_channels, conv.out_channels) == (channels, out_channels)
            assert conv.kernel_size == (3, 3)
            assert conv.padding == (1, 1)
            assert conv.stride == (1, 1)
            assert conv.bias is None
        for norm in (block[1], block[4]):
            assert norm.num_features == out_channels
            assert norm.eps == 1e-5
            assert norm.momentum == 0.1
        for activation in (block[2], block[5]):
            assert activation.negative_slope == 0.01

    assert isinstance(model.pool, nn.MaxPool2d)
    assert (model.pool.kernel_size, model.pool.stride) == (2, 2)
    for decoder, channels in (
        (model.decoder3, (256, 128)),
        (model.decoder2, (128, 64)),
        (model.decoder1, (64, 32)),
    ):
        assert tuple(decoder.children()) == (decoder.upsample, decoder.convolutions)
        upsample = decoder.upsample
        assert isinstance(upsample, nn.ConvTranspose2d)
        assert (upsample.in_channels, upsample.out_channels) == channels
        assert upsample.kernel_size == upsample.stride == (2, 2)
        assert upsample.bias is not None
    assert isinstance(model.output, nn.Conv2d)
    assert (model.output.in_channels, model.output.out_channels) == (32, 3)
    assert model.output.kernel_size == (1, 1)
    assert model.output.bias is not None
    assert isinstance(model.sigmoid, nn.Sigmoid)


def test_paper_patch_unet_output_and_skip_connections():
    model = PaperPatchUNet().eval()
    outputs = {}
    decoder_inputs = {}

    def remember_output(module, inputs, output):
        outputs[module] = output

    def remember_input(module, inputs):
        decoder_inputs[module] = inputs[0]

    stages = (
        (model.encoder3, model.decoder3, 128, 64),
        (model.encoder2, model.decoder2, 64, 128),
        (model.encoder1, model.decoder1, 32, 256),
    )
    for encoder, decoder, _, _ in stages:
        encoder.register_forward_hook(remember_output)
        decoder.upsample.register_forward_hook(remember_output)
        decoder.convolutions.register_forward_pre_hook(remember_input)
    model.bottleneck.register_forward_hook(remember_output)
    model.output.register_forward_hook(remember_output)

    with torch.inference_mode():
        probabilities = model(torch.rand(1, 3, 256, 256))

    assert probabilities.shape == (1, 3, 256, 256)
    assert torch.isfinite(probabilities).all()
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    assert torch.equal(probabilities, outputs[model.output].sigmoid())
    assert outputs[model.bottleneck].shape == (1, 256, 32, 32)
    for encoder, decoder, channels, size in stages:
        skip = outputs[encoder]
        upsampled = outputs[decoder.upsample]
        combined = decoder_inputs[decoder.convolutions]
        assert skip.shape == upsampled.shape == (1, channels, size, size)
        assert combined.shape == (1, 2 * channels, size, size)
        assert torch.equal(combined[:, :channels], skip)
        assert torch.equal(combined[:, channels:], upsampled)


def test_paper_patch_unet_gradients_are_finite():
    model = PaperPatchUNet()
    image = torch.rand(1, 3, 256, 256, requires_grad=True)
    model(image).mean().backward()

    assert image.grad is not None
    assert torch.isfinite(image.grad).all()
    assert torch.count_nonzero(image.grad)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("shape", [
    (3, 256, 256),
    (1, 1, 256, 256),
    (1, 3, 255, 256),
    (1, 3, 256, 128),
])
def test_paper_patch_unet_rejects_invalid_input_shapes(shape):
    with pytest.raises(ValueError, match=r"Expected input shape \[B, 3, 256, 256\]"):
        PaperPatchUNet()(torch.zeros(shape))


def test_paper_patch_unet_state_dict_round_trip():
    model = PaperPatchUNet().eval()
    loaded = PaperPatchUNet().eval()
    image = torch.rand(1, 3, 256, 256)
    with BytesIO() as checkpoint:
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded.load_state_dict(state_dict, strict=True)

    with torch.inference_mode():
        torch.testing.assert_close(loaded(image), model(image), rtol=0, atol=0)


def test_paper_patch_unet_trainable_parameter_count():
    model = PaperPatchUNet()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1_927_075
