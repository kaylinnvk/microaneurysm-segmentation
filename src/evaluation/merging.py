"""Merge high-resolution patch predictions with coarse segmentation."""

from collections.abc import Sequence

import torch


def merge_patch_predictions(
    coarse_probs: torch.Tensor,
    patch_probs: torch.Tensor,
    coordinates: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Merge patch probabilities into an original-resolution coarse map.

    Args:
        coarse_probs: [1, H, W] original-resolution probabilities.
        patch_probs: [N, 1, P, P] high-resolution probabilities.
        coordinates: N top-left (x, y) original-image positions.

    Returns:
        [1, H, W] merged probability map.

    Overlapping patch predictions are averaged.
    Uncovered pixels retain their original coarse probabilities.
    """
    if coarse_probs.ndim != 3 or coarse_probs.shape[0] != 1:
        raise ValueError("coarse_probs must have shape [1, H, W]")

    if patch_probs.ndim != 4 or patch_probs.shape[1] != 1:
        raise ValueError("patch_probs must have shape [N, 1, P, P]")

    if len(coordinates) != patch_probs.shape[0]:
        raise ValueError(
            "Number of coordinates must match patch predictions"
        )

    if patch_probs.shape[2] != patch_probs.shape[3]:
        raise ValueError("Patch predictions must be square")

    if not coarse_probs.is_floating_point():
        raise ValueError("coarse_probs must be floating-point")

    if not patch_probs.is_floating_point():
        raise ValueError("patch_probs must be floating-point")

    if coarse_probs.device != patch_probs.device:
        raise ValueError("Predictions must be on the same device")

    if (
        not torch.isfinite(coarse_probs).all()
        or not torch.isfinite(patch_probs).all()
    ):
        raise ValueError("Predictions must contain only finite values")

    if (
        torch.any((coarse_probs < 0) | (coarse_probs > 1))
        or torch.any((patch_probs < 0) | (patch_probs > 1))
    ):
        raise ValueError("Inputs must be probabilities between 0 and 1")

    _, height, width = coarse_probs.shape
    patch_size = patch_probs.shape[-1]

    if patch_size <= 0:
        raise ValueError("Patch size must be positive")

    # Accumulate predictions from every selected patch.
    patch_sum = torch.zeros_like(coarse_probs)
    patch_count = torch.zeros_like(coarse_probs)

    for prediction, coordinate in zip(patch_probs, coordinates):
        x, y = coordinate

        if not isinstance(x, int) or not isinstance(y, int):
            raise ValueError("Coordinates must be integer (x, y) pairs")

        if (
            x < 0 or y < 0
            or x + patch_size > width
            or y + patch_size > height
        ):
            raise ValueError("Patch lies outside original image bounds")

        region = (
            slice(y, y + patch_size),
            slice(x, x + patch_size),
        )

        patch_sum[:, region[0], region[1]] += prediction
        patch_count[:, region[0], region[1]] += 1

    # Avoid dividing by zero in areas with no selected patches.
    patch_average = patch_sum / patch_count.clamp_min(1)

    # Use refined probabilities wherever patches have coverage.
    merged = torch.where(
        patch_count > 0,
        patch_average,
        coarse_probs,
    )

    return merged
