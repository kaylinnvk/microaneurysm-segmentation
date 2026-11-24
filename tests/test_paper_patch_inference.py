import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.data_processing.preprocessing import paper_preprocess
from src.inference.paper_patch_inference import (
    PAPER_COORDINATES,
    load_paper_model,
    predict_canvas,
    predict_image,
    predict_original_from_canvas,
)
from src.models.paper_patch_unet import PaperPatchUNet


class RecordingGreenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []
        self.patch_markers = []

    def forward(self, patches):
        assert not self.training and torch.is_inference_mode_enabled()
        assert not patches.requires_grad
        assert patches.shape[1:] == (3, 256, 256)
        self.batch_sizes.append(len(patches))
        self.patch_markers.extend(patches[:, 0, 32, 32].tolist())
        green = patches[:, 0]
        return torch.stack((torch.full_like(green, 0.95), green, torch.full_like(green, 0.05)), dim=1)


@pytest.mark.parametrize(("batch_size", "batches"), [(1, [1] * 9), (4, [4, 4, 1]), (9, [9])])
def test_nine_tiles_stitch_green_exactly_across_seams(batch_size, batches):
    expected_origins = (
        (0, 0), (256, 0), (512, 0),
        (0, 256), (256, 256), (512, 256),
        (0, 512), (256, 512), (512, 512),
    )
    assert PAPER_COORDINATES == expected_origins
    coverage = torch.zeros(768, 768, dtype=torch.uint8)
    canvas = torch.zeros(3, 768, 768)
    markers = torch.arange(1, 10, dtype=torch.float32) / 16
    for (x, y), marker in zip(expected_origins, markers, strict=True):
        coverage[y:y + 256, x:x + 256] += 1
        canvas[0, y:y + 256, x:x + 256] = marker
    assert (coverage == 1).all()
    canvas[0, 250:263, 247:265] = 0.875
    canvas.requires_grad_()

    model = RecordingGreenModel()
    probabilities = predict_canvas(model, canvas, batch_size=batch_size, device="cpu")
    assert model.batch_sizes == batches
    assert model.patch_markers == markers.tolist()
    assert not model.training and not probabilities.requires_grad
    assert probabilities.shape == (1, 768, 768)
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    assert torch.equal(probabilities, canvas[:1])


def test_restore_rectangular_clamped_crop_and_remove_padding():
    crop = torch.arange(48, dtype=torch.float32).reshape(6, 8) / 64
    canvas = torch.full((3, 768, 768), 0.99)
    canvas[0, 96:672, :] = crop.repeat_interleave(96, dim=0).repeat_interleave(96, dim=1)
    metadata = {
        "original_size": (11, 14),
        "crop_box": (3, 0, 11, 6),
        "crop_size": (6, 8),
        "resized_size": (576, 768),
        "scale_x": 96.0,
        "scale_y": 96.0,
        "padding": (96, 0, 96, 0),
        "canvas_size": 768,
        "preprocessing": "paper",
    }
    result = predict_original_from_canvas(RecordingGreenModel(), canvas, metadata)

    expected = torch.zeros(1, 11, 14)
    expected[0, :6, 3:11] = crop
    assert torch.equal(result.canvas_probabilities, canvas[:1])
    assert torch.equal(result.original_probabilities, expected)
    assert result.metadata == metadata and result.metadata is not metadata


def test_original_image_uses_existing_preprocessing_without_annotation():
    yy, xx = np.indices((128, 190))
    image = Image.fromarray(np.stack((xx, xx + yy // 2, yy), axis=-1).astype(np.uint8))
    annotation = Image.new("L", image.size, color=255)
    enhanced, _, _, metadata = paper_preprocess(image, annotation)
    expected = torch.from_numpy(np.asarray(enhanced, dtype=np.float32)[:, :, 0] / 255)
    assert expected.max() > 0

    result = predict_image(RecordingGreenModel(), image)

    assert torch.equal(result.canvas_probabilities[0], expected)
    assert result.original_probabilities.shape == (1, 128, 190)
    assert result.metadata == metadata


@pytest.mark.parametrize("checkpoint_kind", ["state_dict", "best", "last"])
def test_load_paper_checkpoint_without_modifying_file(tmp_path, checkpoint_kind):
    path = tmp_path / "paper.pt"
    state = PaperPatchUNet().state_dict()
    checkpoint = state if checkpoint_kind == "state_dict" else {
        "format": "paper_patch_unet_v1",
        "kind": checkpoint_kind,
        "model_state_dict": state,
    }
    torch.save(checkpoint, path)
    original = path.read_bytes()

    model = load_paper_model(path, device="cpu")

    assert isinstance(model, PaperPatchUNet) and not model.training
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
    assert path.read_bytes() == original


def test_paper_inference_rejects_invalid_canvas_batch_and_output():
    model = RecordingGreenModel()
    canvas = torch.zeros(3, 768, 768)
    with pytest.raises(ValueError, match="RGB canvas"):
        predict_canvas(model, canvas[:, :256])
    with pytest.raises(ValueError, match="batch_size"):
        predict_canvas(model, canvas, batch_size=0)
    with pytest.raises(ValueError, match="RGB probabilities"):
        predict_canvas(nn.Conv2d(3, 1, 1), canvas)
    with pytest.raises(ValueError, match="Green probabilities"):
        predict_canvas(ConstantOutput(float("nan")), canvas)


class ConstantOutput(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, patches):
        return torch.full_like(patches, self.value)


def test_paper_restoration_rejects_crop_outside_image():
    metadata = {"original_size": (10, 20), "crop_box": (-1, 0, 10, 10)}
    with pytest.raises(ValueError, match="within the original image"):
        predict_original_from_canvas(RecordingGreenModel(), torch.zeros(3, 768, 768), metadata)
