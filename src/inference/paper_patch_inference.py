"""PaperPatchUNet inference on the fixed nine-tile retinal grid."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.patches import extract_patch, generate_patch_coordinates
from src.data_processing.preprocessing import paper_preprocess
from src.models.paper_patch_unet import PaperPatchUNet


CANVAS_SIZE = 768
PATCH_SIZE = 256
PAPER_COORDINATES = tuple(generate_patch_coordinates(
    (CANVAS_SIZE, CANVAS_SIZE), patch_size=PATCH_SIZE, stride=PATCH_SIZE,
))


@dataclass(frozen=True)
class PaperPrediction:
    """Continuous CPU probabilities in canvas and original coordinates."""

    canvas_probabilities: torch.Tensor
    original_probabilities: torch.Tensor
    metadata: dict


def _resolve_device(device: str | torch.device) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def load_paper_model(
    checkpoint_path: str | Path, device: str | torch.device = "auto",
) -> PaperPatchUNet:
    """Load a tensor-only state dict or a Phase 4 paper checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a PaperPatchUNet checkpoint or state dict")
    if checkpoint.get("format", "paper_patch_unet_v1") != "paper_patch_unet_v1":
        raise ValueError("Unsupported PaperPatchUNet checkpoint format")
    model = PaperPatchUNet()
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.to(_resolve_device(device)).eval()


@torch.inference_mode()
def predict_canvas(
    model: nn.Module,
    canvas: torch.Tensor,
    *,
    batch_size: int = 4,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Stitch the green probabilities into a CPU tensor of shape [1, 768, 768].

    The canvas is float32 RGB in [0, 1]. When a device is supplied the model
    is moved there. Inference leaves the model in evaluation mode.
    """
    if canvas.shape != (3, CANVAS_SIZE, CANVAS_SIZE) or canvas.dtype != torch.float32:
        raise ValueError("Expected a float32 RGB canvas with shape [3, 768, 768]")
    if not ((0 <= canvas) & (canvas <= 1)).all():
        raise ValueError("Canvas values must be finite and in [0, 1]")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    if device is None:
        placement = next(chain(model.parameters(), model.buffers()), canvas)
        target = placement.device
    else:
        target = _resolve_device(device)
        model.to(target)
    model.eval()

    probability_map = None
    for first in range(0, len(PAPER_COORDINATES), batch_size):
        coordinates = PAPER_COORDINATES[first:first + batch_size]
        patches = torch.stack([extract_patch(canvas, xy, PATCH_SIZE) for xy in coordinates])
        prediction = model(patches.to(target))
        expected = (len(coordinates), 3, PATCH_SIZE, PATCH_SIZE)
        if prediction.shape != expected or not prediction.is_floating_point():
            raise ValueError(f"Expected floating RGB probabilities of shape {expected}")

        green = prediction[:, 1].cpu()
        if probability_map is None:
            probability_map = green.new_empty((1, CANVAS_SIZE, CANVAS_SIZE))
        for (x, y), tile in zip(coordinates, green, strict=True):
            probability_map[0, y:y + PATCH_SIZE, x:x + PATCH_SIZE] = tile

    if not ((0 <= probability_map) & (probability_map <= 1)).all():
        raise ValueError("Green probabilities must be finite and in [0, 1]")
    return probability_map


@torch.inference_mode()
def predict_original_from_canvas(
    model: nn.Module,
    canvas: torch.Tensor,
    metadata: dict,
    *,
    batch_size: int = 4,
    device: str | torch.device | None = None,
) -> PaperPrediction:
    """Use the recorded crop and padding to restore probabilities to source size."""
    if metadata.get("preprocessing", "paper") != "paper":
        raise ValueError("Expected paper preprocessing metadata")
    if metadata.get("canvas_size", CANVAS_SIZE) != CANVAS_SIZE:
        raise ValueError("Metadata must describe a 768×768 canvas")
    if "crop_box" not in metadata:
        raise ValueError("Paper preprocessing metadata must include crop_box")
    x0, y0, x1, y1 = metadata["crop_box"]
    height, width = metadata["original_size"]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("crop_box must lie within the original image")

    probabilities = predict_canvas(model, canvas, batch_size=batch_size, device=device)
    original = restore_probability_map(probabilities, metadata)
    return PaperPrediction(probabilities, original, dict(metadata))


def predict_image(
    model: nn.Module,
    image: Image.Image,
    *,
    batch_size: int = 4,
    device: str | torch.device | None = None,
) -> PaperPrediction:
    """Preprocess and predict an original RGB image without an MA annotation."""
    # The existing transform takes an aligned mask. A blank mask supplies that
    # argument while localization and RGB enhancement depend only on the image.
    enhanced, _, _, metadata = paper_preprocess(
        image, Image.new("L", image.size), canvas_size=CANVAS_SIZE,
    )
    rgb = np.asarray(enhanced, dtype=np.float32) / 255.0
    canvas = torch.from_numpy(rgb.transpose(2, 0, 1).copy())
    return predict_original_from_canvas(model, canvas, metadata, batch_size=batch_size, device=device)
