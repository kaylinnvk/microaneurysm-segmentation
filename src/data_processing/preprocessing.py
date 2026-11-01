"""Preprocessing utilities for retinal image segmentation."""

from PIL import Image, ImageOps


def resize_and_pad(
    image: Image.Image,
    mask: Image.Image,
    target_size: tuple[int, int] = (1024, 1024),
):
    """Resize while preserving aspect ratio, then pad to target size.

    Args:
        image: RGB retinal image.
        mask: Single-channel microaneurysm mask.
        target_size: (height, width).

    Returns:
        processed_image, processed_mask, valid_mask, metadata

    Metadata includes dimensions and padding needed to reverse
    the coordinate transformation.
    """
    if image.size != mask.size:
        raise ValueError("Image and mask dimensions must match.")

    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError("Target dimensions must be positive.")

    original_w, original_h = image.size

    # Fit inside the target canvas without changing aspect ratio.
    scale = min(
        target_w / original_w,
        target_h / original_h,
    )

    new_w = min(target_w, max(1, round(original_w * scale)))
    new_h = min(target_h, max(1, round(original_h * scale)))

    image = image.resize(
        (new_w, new_h),
        resample=Image.Resampling.BILINEAR,
    )
    mask = mask.resize(
        (new_w, new_h),
        resample=Image.Resampling.NEAREST,
    )

    # Center the resized image within the target canvas.
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top

    padding = (pad_left, pad_top, pad_right, pad_bottom)

    # 1 = real image region, 0 = padding
    valid_mask = Image.new("L", (new_w, new_h), 1)
    valid_mask = ImageOps.expand(
        valid_mask,
        border=padding,
        fill=0,
    )

    image = ImageOps.expand(image, border=padding, fill=0)
    mask = ImageOps.expand(mask, border=padding, fill=0)

    metadata = {
        "original_size": (original_h, original_w),
        "resized_size": (new_h, new_w),
        "scale_x": new_w / original_w,
        "scale_y": new_h / original_h,
        "padding": (pad_top, pad_left, pad_bottom, pad_right),
    }
    
    return image, mask, valid_mask, metadata
