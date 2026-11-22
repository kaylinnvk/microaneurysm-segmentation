"""Coordinate mapping between original and coarse retinal images."""

import torch
import torch.nn.functional as F


def original_to_coarse(
    x: float,
    y: float,
    metadata: dict,
) -> tuple[float, float]:
    """Map an original-image point to the padded coarse image."""
    top, left, _, _ = metadata["padding"]

    crop_x, crop_y = metadata.get("crop_box", (0, 0, 0, 0))[:2]
    return ((x - crop_x) * metadata["scale_x"] + left,
            (y - crop_y) * metadata["scale_y"] + top)


def coarse_to_original(
    x: float,
    y: float,
    metadata: dict,
) -> tuple[float, float]:
    """Map a padded coarse-image point to original coordinates.

    Raises ValueError if the point is outside the valid image area.
    Coordinates use continuous image-boundary conventions.
    """
    top, left, _, _ = metadata["padding"]
    resized_h, resized_w = metadata["resized_size"]

    if not (
        left <= x <= left + resized_w
        and top <= y <= top + resized_h
    ):
        raise ValueError("Point lies outside the valid image region")

    crop_x, crop_y = metadata.get("crop_box", (0, 0, 0, 0))[:2]
    return ((x - left) / metadata["scale_x"] + crop_x,
            (y - top) / metadata["scale_y"] + crop_y)


def original_box_to_coarse(
    coordinate: tuple[int, int],
    patch_size: int,
    metadata: dict,
) -> tuple[float, float, float, float]:
    """Map an original square patch to a coarse (x1, y1, x2, y2) box."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    x, y = coordinate
    original_h, original_w = metadata["original_size"]

    if (
        x < 0 or y < 0
        or x + patch_size > original_w
        or y + patch_size > original_h
    ):
        raise ValueError("Patch extends beyond the original image")

    x1, y1 = original_to_coarse(x, y, metadata)
    x2, y2 = original_to_coarse(
        x + patch_size, y + patch_size, metadata
    )

    return x1, y1, x2, y2


def restore_probability_map(
    probability_map: torch.Tensor,
    metadata: dict,
) -> torch.Tensor:
    """Remove coarse padding and resize probabilities to original size.

    Accepts [H, W] or [1, H, W] tensors.
    Returns a float tensor with the same number of dimensions.

    Input must contain probabilities, not raw model logits.
    """
    if metadata.get("spatially_augmented"):
        raise ValueError(
            "Cannot restore coordinates from spatially augmented metadata"
        )

    if probability_map.ndim not in (2, 3):
        raise ValueError("Expected probability map [H,W] or [1,H,W]")

    if probability_map.ndim == 3 and probability_map.shape[0] != 1:
        raise ValueError("Expected one probability channel")

    if not probability_map.is_floating_point():
        raise ValueError("Probability map must have floating-point values")

    top, left, bottom, right = metadata["padding"]
    resized_h, resized_w = metadata["resized_size"]
    original_h, original_w = metadata["original_size"]

    height, width = probability_map.shape[-2:]

    if (
        min(original_h, original_w, resized_h, resized_w) <= 0
        or min(top, left, bottom, right) < 0
        or top + resized_h + bottom != height
        or left + resized_w + right != width
    ):
        raise ValueError("Probability map shape and metadata disagree")

    # Crop away artificial borders.
    cropped = probability_map[
        ...,
        top:top + resized_h,
        left:left + resized_w,
    ]

    # Bilinearly interpolate probabilities.  Paper preprocessing restores to
    # its crop first; baseline restores directly to its original canvas.
    output_size = (original_h, original_w)
    if "crop_box" in metadata:
        x0, y0, x1, y1 = metadata["crop_box"]
        output_size = (y1 - y0, x1 - x0)
    restored = F.interpolate(
        cropped.reshape(1, 1, resized_h, resized_w),
        size=output_size,
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    # Paper preprocessing additionally crops before resize.  Restore into a
    # zero-valued original canvas (probabilities outside the crop are invalid).
    if "crop_box" in metadata:
        x0, y0, x1, y1 = metadata["crop_box"]
        canvas = restored.new_zeros((original_h, original_w))
        canvas[y0:y1, x0:x1] = restored
        restored = canvas

    if probability_map.ndim == 3:
        restored = restored.unsqueeze(0)

    return restored
