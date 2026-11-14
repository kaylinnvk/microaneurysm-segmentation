"""Stable-order patch inference and original-resolution reconstruction."""

import math
from collections.abc import Sequence
from numbers import Real

import torch

from src.data_processing.patches import extract_patch, generate_patch_coordinates
from src.evaluation.merging import merge_patch_predictions


@torch.inference_mode()
def predict_patches(model: torch.nn.Module, patches: torch.Tensor,
                    coordinates: Sequence[tuple[int, int]],
                    batch_size: int = 16, device: str | torch.device | None = None
                    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Return probabilities [N,1,P,P] and matching integer (x,y) coordinates."""
    if patches.ndim != 4 or patches.shape[1] != 3:
        raise ValueError("patches must have shape [N,3,P,P]")
    if len(coordinates) != len(patches) or batch_size <= 0:
        raise ValueError("coordinates must match patches and batch_size be positive")
    coords = []
    for coordinate in coordinates:
        if len(coordinate) != 2:
            raise ValueError("Coordinates must be integer (x, y) pairs")
        x, y = coordinate
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or int(value) != value
            for value in (x, y)
        ):
            raise ValueError("Coordinates must be finite integers")
        coords.append((int(x), int(y)))
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    outputs = []
    try:
        for start in range(0, len(patches), batch_size):
            logits = model(patches[start:start + batch_size].to(target_device))
            expected = (len(logits), 1, *patches.shape[-2:])
            if tuple(logits.shape) != expected:
                raise ValueError(f"Model must return {expected}, got {tuple(logits.shape)}")
            outputs.append(torch.sigmoid(logits).cpu())
    finally:
        for module, training in training_states:
            module.training = training
    result = torch.cat(outputs) if outputs else torch.empty(
        (0, 1, *patches.shape[-2:]), dtype=patches.dtype
    )
    return result, coords


@torch.inference_mode()
def reconstruct_probability_map(model: torch.nn.Module, image: torch.Tensor,
                                patch_size: int = 256, stride: int = 128,
                                batch_size: int = 16,
                                device: str | torch.device | None = None,
                                return_patches: bool = False):
    """Exhaustively predict and overlap-average patches into [1,H,W]."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must have shape [3,H,W]")
    coords = generate_patch_coordinates(tuple(image.shape[-2:]), patch_size, stride)
    patches = torch.stack([extract_patch(image, xy, patch_size) for xy in coords])
    probs, ordered_coords = predict_patches(model, patches, coords, batch_size, device)
    device = probs.device
    empty = torch.zeros((1, *image.shape[-2:]), dtype=probs.dtype, device=device)
    merged = merge_patch_predictions(empty, probs.to(device), ordered_coords)
    if return_patches:
        return {"probability_map": merged, "patch_probabilities": probs,
                "coordinates": ordered_coords}
    return merged
