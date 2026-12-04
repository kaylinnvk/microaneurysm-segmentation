"""Feature extraction for benefit-aware patch selection.

All features come only from the coarse probability map and candidate
coordinates.  Ground-truth masks and Patch U-Net predictions must not be
passed to these functions.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

FEATURE_NAMES = (
    "prob_max",
    "prob_mean",
    "prob_std",
    "prob_p90",
    "prob_fraction_gt_0.5",
    "entropy_mean",
    "entropy_max",
)


@dataclass(frozen=True)
class PatchFeatures:
    """Features for one candidate patch."""

    coordinate: tuple[int, int]
    feature_names: tuple[str, ...]
    values: torch.Tensor


def validate_probability_map(probabilities: torch.Tensor) -> torch.Tensor:
    """Validate and return a [1,H,W] coarse probability map."""
    if probabilities.ndim != 3 or probabilities.shape[0] != 1:
        raise ValueError("Expected probabilities with shape [1,H,W]")
    if not probabilities.is_floating_point():
        raise ValueError("Probabilities must be floating-point")
    if not torch.isfinite(probabilities).all().item():
        raise ValueError("Probabilities must contain only finite values")
    if torch.any((probabilities < 0) | (probabilities > 1)).item():
        raise ValueError("Probabilities must be between 0 and 1")
    return probabilities


def logits_to_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Convert coarse U-Net logits to probabilities.

    Use this only when the caller actually supplies logits.  During selector
    training and inference, probability-map features should normally receive
    sigmoid-transformed coarse outputs directly.
    """
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("Expected logits with shape [1,H,W]")
    if not logits.is_floating_point():
        raise ValueError("Logits must be floating-point")
    if not torch.isfinite(logits).all().item():
        raise ValueError("Logits must contain only finite values")
    return torch.sigmoid(logits)


def binary_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    """Calculate numerically stable pixel-wise binary entropy.

    H(p) = -p log(p) - (1-p) log(1-p).
    Probabilities are clipped only inside this calculation.
    """
    probabilities = validate_probability_map(probabilities)
    return _binary_entropy(probabilities)


def _binary_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(probabilities.dtype).eps
    clipped = probabilities.clamp(eps, 1 - eps)
    return -(clipped * torch.log(clipped) + (1 - clipped) * torch.log1p(-clipped))


def _patch_quantile(pixels: torch.Tensor, quantile: float) -> torch.Tensor:
    """Compute the linear quantile using only the required order statistics."""
    if pixels.dtype not in (torch.float32, torch.float64) or (
        pixels.is_cuda and torch.are_deterministic_algorithms_enabled()
    ):
        return torch.quantile(pixels, quantile, dim=1)
    # Match torch.quantile's rank arithmetic in the input dtype.
    rank = (
        torch.tensor(quantile, dtype=pixels.dtype, device="cpu")
        * (pixels.shape[1] - 1)
    ).item()
    lower_index = int(rank)
    weight = rank - lower_index
    lower = pixels.kthvalue(lower_index + 1, dim=1).values
    if weight == 0:
        return lower
    upper = pixels.kthvalue(lower_index + 2, dim=1).values
    return torch.lerp(lower, upper, weight)


def extract_patch_features(
    probabilities: torch.Tensor,
    coordinates: Sequence[tuple[int, int]],
    patch_size: int,
    threshold: float = 0.5,
    percentile: float = 90.0,
) -> list[PatchFeatures]:
    """Extract fixed, inference-safe features for each candidate patch.

    Coordinates use top-left ``(x,y)`` conventions in the probability-map
    coordinate system.  The returned values are ordered by ``FEATURE_NAMES``.

    Args:
        probabilities: [1,H,W] coarse probability map.
        coordinates: Candidate top-left (x,y) coordinates.
        patch_size: Square patch size in probability-map pixels.
        threshold: Probability threshold for the high-probability fraction.
        percentile: Probability percentile from 0 to 100.

    Returns:
        One PatchFeatures record per coordinate, in input order.
    """
    probabilities = validate_probability_map(probabilities)

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("Candidate coordinates must be unique")

    _, height, width = probabilities.shape
    for x, y in coordinates:
        if (
            not isinstance(x, int)
            or not isinstance(y, int)
            or x < 0
            or y < 0
            or x + patch_size > width
            or y + patch_size > height
        ):
            raise ValueError("Candidate patch is outside the probability map")
    if not coordinates:
        return []

    entropy = _binary_entropy(probabilities)
    patches = torch.stack(
        [
            probabilities[0, y : y + patch_size, x : x + patch_size]
            for x, y in coordinates
        ]
    )
    entropy_patches = torch.stack(
        [
            entropy[0, y : y + patch_size, x : x + patch_size]
            for x, y in coordinates
        ]
    )
    flattened = patches.flatten(start_dim=1)
    values = torch.stack(
        (
            flattened.amax(dim=1),
            flattened.mean(dim=1),
            flattened.std(dim=1, unbiased=False),
            _patch_quantile(flattened, percentile / 100.0),
            (patches > threshold).to(patches.dtype).mean(dim=(1, 2)),
            entropy_patches.mean(dim=(1, 2)),
            entropy_patches.amax(dim=(1, 2)),
        ),
        dim=1,
    )

    if not torch.isfinite(values).all().item():
        raise ValueError("Extracted features must contain only finite values")

    return [
        PatchFeatures(
            coordinate=coordinate,
            feature_names=FEATURE_NAMES,
            values=values[index],
        )
        for index, coordinate in enumerate(coordinates)
    ]


def feature_matrix(records: Sequence[PatchFeatures]) -> torch.Tensor:
    """Stack patch features into [N,F] and verify stable feature ordering."""
    if not records:
        return torch.empty((0, len(FEATURE_NAMES)))

    first_names = records[0].feature_names
    if first_names != FEATURE_NAMES:
        raise ValueError("Feature names do not match the expected order")
    if any(record.feature_names != first_names for record in records):
        raise ValueError("Feature names must be consistent across patches")

    matrix = torch.stack([record.values.flatten() for record in records])
    if matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Unexpected feature matrix width")
    return matrix
