"""Stable-order patch inference and original-resolution reconstruction."""

import math
from collections.abc import Sequence
from numbers import Real

import torch

from src.data_processing.patches import extract_patch, generate_patch_coordinates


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
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    coords = generate_patch_coordinates(tuple(image.shape[-2:]), patch_size, stride)
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    height, width = image.shape[-2:]
    patch_sum = torch.zeros((1, height, width), dtype=torch.float32)
    patch_count = torch.zeros_like(patch_sum)
    patch_outputs = [] if return_patches else None

    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start:start + batch_size]
        patches = torch.stack([
            extract_patch(image, coordinate, patch_size)
            for coordinate in batch_coords
        ])
        probabilities, _ = predict_patches(
            model, patches, batch_coords, batch_size=len(batch_coords), device=target_device
        )
        if probabilities.dtype != patch_sum.dtype:
            patch_sum = patch_sum.to(probabilities.dtype)
            patch_count = patch_count.to(probabilities.dtype)
        for probability, (x, y) in zip(probabilities, batch_coords):
            region = (slice(y, y + patch_size), slice(x, x + patch_size))
            patch_sum[:, region[0], region[1]] += probability
            patch_count[:, region[0], region[1]] += 1
        if patch_outputs is not None:
            patch_outputs.append(probabilities)

    merged = patch_sum / patch_count.clamp_min(1)
    if return_patches:
        return {"probability_map": merged,
                "patch_probabilities": torch.cat(patch_outputs, dim=0),
                "coordinates": coords}
    return merged
