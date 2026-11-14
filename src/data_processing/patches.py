"""Original-resolution patch extraction and training sampling."""

import random

import cv2
import numpy as np
import torch


def _positions(length: int, size: int, stride: int) -> list[int]:
    """Generate positions that also cover the final image edge."""
    if length < size:
        raise ValueError("Image is smaller than the patch size")

    positions = list(range(0, length - size + 1, stride))

    last = length - size
    if positions[-1] != last:
        positions.append(last)

    return positions

def filter_fov_coordinates(
    image: np.ndarray,
    coordinates: list[tuple[int, int]],
    patch_size: int,
    min_coverage: float = 0.05,
    intensity_threshold: int = 13,
) -> list[tuple[int, int]]:
    """
    Keep patches containing sufficient retinal tissue.

    image: RGB uint8 array, shape (H, W, 3)
    coordinates: top-left(x, y) locations
    """
    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must be in [0, 1]")

    if not 0 <= intensity_threshold <= 255:
        raise ValueError("Invalid intensity threshold")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image")

    # Binary FOV estimate using only RGB values
    fov = (image.max(axis=2) > intensity_threshold)

    # Summed-area table, with zero-padded top/left
    integral = np.pad(fov.astype(np.int64), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    height, width = fov.shape
    filtered = []

    for x, y in coordinates:
        x2 = min(x + patch_size, width)
        y2 = min(y + patch_size, height)

        if x < 0 or y < 0 or x2 <= x or y2 <= y:
            raise ValueError("Invalid patch coordinate")

        # Count retinal pixels in the patch
        retinal_pixels = (
            integral[y2, x2]
            - integral[y, x2]
            - integral[y2, x]
            + integral[y, x]
        )

        # Fraction of the full patch footprint
        coverage = retinal_pixels / (patch_size ** 2)

        if coverage >= min_coverage:
            filtered.append((x, y))

    return filtered

def generate_patch_coordinates(
    image_size: tuple[int, int],
    patch_size: int = 256,
    stride: int = 128,
) -> list[tuple[int, int]]:
    """Generate (x, y) top-left coordinates covering an image.

    image_size follows (height, width).
    Coordinates follow (x, y), meaning (column, row).
    """
    height, width = image_size

    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")

    if stride > patch_size:
        raise ValueError(
            "stride must not exceed patch_size for full coverage"
        )

    xs = _positions(width, patch_size, stride)
    ys = _positions(height, patch_size, stride)

    return [(x, y) for y in ys for x in xs]


def extract_patch(
    tensor: torch.Tensor,
    coordinate: tuple[int, int],
    patch_size: int = 256,
) -> torch.Tensor:
    """Extract a [C, P, P] patch from a [C, H, W] tensor."""
    if tensor.ndim != 3:
        raise ValueError("Expected tensor shape [C, H, W]")

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    x, y = coordinate
    _, height, width = tensor.shape

    if (
        x < 0 or y < 0
        or x + patch_size > width
        or y + patch_size > height
    ):
        raise ValueError("Patch coordinates are outside the image")

    return tensor[:, y:y + patch_size, x:x + patch_size]


def sample_training_coordinates(
    mask: torch.Tensor,
    coordinates: list[tuple[int, int]],
    num_patches: int,
    positive_fraction: float = 0.5,
    patch_size: int = 256,
    seed: int = 42,
) -> list[tuple[int, int]]:
    """Sample patches from a fixed grid using ground-truth masks.

    A positive patch contains at least one annotated MA pixel.
    Ground truth is allowed for training sampling, NOT inference.
    """
    if mask.ndim != 3 or mask.shape[0] != 1:
        raise ValueError("Expected mask shape [1, H, W]")

    if num_patches < 0:
        raise ValueError("num_patches must be nonnegative")

    if not 0 <= positive_fraction <= 1:
        raise ValueError("positive_fraction must be between 0 and 1")

    if len(set(coordinates)) != len(coordinates):
        raise ValueError("Coordinates must be unique")

    mask_array = (mask[0].detach().cpu().numpy() > 0).astype(np.uint8)
    integral = cv2.integral(mask_array, sdepth=cv2.CV_32S)
    height, width = mask_array.shape
    positive = []
    negative = []
    for coordinate in coordinates:
        extract_patch(mask, coordinate, patch_size)
        x, y = coordinate
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
            raise ValueError("Patch coordinates are outside the image")
        count = (
            integral[y + patch_size, x + patch_size]
            - integral[y, x + patch_size]
            - integral[y + patch_size, x]
            + integral[y, x]
        )
        if count > 0:
            positive.append(coordinate)
        else:
            negative.append(coordinate)

    rng = random.Random(seed)
    rng.shuffle(positive)
    rng.shuffle(negative)

    count = min(num_patches, len(coordinates))
    target_positive = round(count * positive_fraction)

    num_positive = min(target_positive, len(positive))
    num_negative = min(count - num_positive, len(negative))

    selected = positive[:num_positive] + negative[:num_negative]

    # Fill any remaining slots from unused candidates.
    if len(selected) < count:
        chosen = set(selected)
        remaining = [
            c for c in positive + negative
            if c not in chosen
        ]
        selected.extend(remaining[:count - len(selected)])

    rng.shuffle(selected)
    return selected
