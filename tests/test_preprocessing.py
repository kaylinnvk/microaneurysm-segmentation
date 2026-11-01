"""Unit tests for image and mask preprocessing."""

import numpy as np
import pytest
from PIL import Image

from src.data_processing.preprocessing import resize_and_pad


def make_sample(width=300, height=200):
    image = Image.new("RGB", (width, height), (120, 80, 60))
    mask = Image.new("L", (width, height), 0)
    return image, mask


def test_output_dimensions():
    image, mask = make_sample()

    processed_image, processed_mask, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    assert processed_image.size == (100, 100)
    assert processed_mask.size == (100, 100)
    assert metadata["original_size"] == (200, 300)
    assert metadata["resized_size"] == (67, 100)


def test_padding():
    image, mask = make_sample()

    _, _, metadata = resize_and_pad(image, mask, (100, 100))

    top, left, bottom, right = metadata["padding"]

    assert (top, left, bottom, right) == (16, 0, 17, 0)
    assert metadata["resized_size"][0] + top + bottom == 100
    assert metadata["resized_size"][1] + left + right == 100


def test_no_padding_for_matching_aspect_ratio():
    image, mask = make_sample(200, 100)

    _, _, metadata = resize_and_pad(image, mask, (100, 200))

    assert metadata["padding"] == (0, 0, 0, 0)
    assert metadata["scale_x"] == pytest.approx(1.0)
    assert metadata["scale_y"] == pytest.approx(1.0)


def test_mask_stays_binary():
    image, mask = make_sample()

    # White microaneurysm region
    mask_array = np.zeros((200, 300), dtype=np.uint8)
    mask_array[70:90, 120:140] = 255
    mask = Image.fromarray(mask_array)

    _, processed_mask, _ = resize_and_pad(
        image, mask, (100, 100)
    )

    values = set(np.unique(np.asarray(processed_mask)))

    assert values.issubset({0, 255})
    assert 255 in values


def test_padding_is_black():
    image, mask = make_sample()

    processed_image, processed_mask, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    top = metadata["padding"][0]

    assert top > 0
    assert processed_image.getpixel((50, 0)) == (0, 0, 0)
    assert processed_mask.getpixel((50, 0)) == 0


def test_mismatched_dimensions():
    image = Image.new("RGB", (300, 200))
    mask = Image.new("L", (200, 300))

    with pytest.raises(ValueError):
        resize_and_pad(image, mask)


def test_invalid_target_size():
    image, mask = make_sample()

    with pytest.raises(ValueError):
        resize_and_pad(image, mask, (0, 100))