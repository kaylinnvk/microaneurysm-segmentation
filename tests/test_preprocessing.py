"""Unit tests for retinal image preprocessing."""

import numpy as np
import pytest
from PIL import Image

from src.data_processing.preprocessing import resize_and_pad


def make_sample(width=300, height=200):
    """Create a synthetic RGB image and empty segmentation mask."""
    image = Image.new("RGB", (width, height), (120, 80, 60))
    mask = Image.new("L", (width, height), 0)
    return image, mask


def test_output_dimensions():
    image, mask = make_sample()

    processed_image, processed_mask, valid_mask, metadata = (
        resize_and_pad(image, mask, (100, 100))
    )

    assert processed_image.size == (100, 100)
    assert processed_mask.size == (100, 100)
    assert valid_mask.size == (100, 100)

    assert metadata["original_size"] == (200, 300)
    assert metadata["resized_size"] == (67, 100)


def test_padding():
    image, mask = make_sample()

    _, _, _, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    top, left, bottom, right = metadata["padding"]

    assert (top, left, bottom, right) == (16, 0, 17, 0)
    assert metadata["resized_size"][0] + top + bottom == 100
    assert metadata["resized_size"][1] + left + right == 100


def test_no_padding_for_matching_aspect_ratio():
    image, mask = make_sample(200, 100)

    _, _, valid_mask, metadata = resize_and_pad(
        image, mask, (100, 200)
    )

    assert metadata["padding"] == (0, 0, 0, 0)
    assert metadata["scale_x"] == pytest.approx(1.0)
    assert metadata["scale_y"] == pytest.approx(1.0)

    assert np.all(np.asarray(valid_mask) == 1)


def test_mask_stays_binary():
    image, mask = make_sample()

    mask_array = np.zeros((200, 300), dtype=np.uint8)
    mask_array[70:90, 120:140] = 255
    mask = Image.fromarray(mask_array)

    _, processed_mask, _, _ = resize_and_pad(
        image, mask, (100, 100)
    )

    values = set(np.unique(np.asarray(processed_mask)))

    assert values.issubset({0, 255})
    assert 255 in values


@pytest.mark.parametrize("foreground_value", [1, 255])
def test_mask_preserves_encoding(foreground_value):
    """Support both IDRiD (0/1) and DDR (0/255) masks."""
    image, _ = make_sample()

    mask_array = np.zeros((200, 300), dtype=np.uint8)
    mask_array[60:100, 100:150] = foreground_value
    mask = Image.fromarray(mask_array)

    _, processed_mask, _, _ = resize_and_pad(
        image, mask, (100, 100)
    )

    values = set(np.unique(np.asarray(processed_mask)))

    assert values.issubset({0, foreground_value})
    assert foreground_value in values


def test_padding_is_black():
    image, mask = make_sample()

    processed_image, processed_mask, _, metadata = (
        resize_and_pad(image, mask, (100, 100))
    )

    top = metadata["padding"][0]

    assert top > 0
    assert processed_image.getpixel((50, 0)) == (0, 0, 0)
    assert processed_mask.getpixel((50, 0)) == 0


def test_valid_region_mask():
    image, mask = make_sample()

    _, _, valid_mask, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    valid = np.asarray(valid_mask)
    top, left, bottom, right = metadata["padding"]

    assert valid.shape == (100, 100)

    # Padding must be invalid.
    assert np.all(valid[:top, :] == 0)
    assert np.all(valid[100 - bottom:, :] == 0)
    assert np.all(valid[:, :left] == 0)
    assert np.all(valid[:, 100 - right:] == 0)

    # Resized image area must be valid.
    assert np.all(
        valid[
            top:100 - bottom,
            left:100 - right,
        ] == 1
    )

    assert set(np.unique(valid)) == {0, 1}


def test_valid_mask_matches_resized_region():
    """The number of valid pixels equals the resized image area."""
    image, mask = make_sample()

    _, _, valid_mask, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    resized_h, resized_w = metadata["resized_size"]

    assert np.asarray(valid_mask).sum() == resized_h * resized_w


def test_coordinate_mapping():
    """Check that recorded scales and padding map points correctly."""
    image, mask = make_sample()

    _, _, _, metadata = resize_and_pad(
        image, mask, (100, 100)
    )

    top, left, _, _ = metadata["padding"]
    scale_x = metadata["scale_x"]
    scale_y = metadata["scale_y"]

    # Choose a point in the original image.
    x_original, y_original = 150, 100

    # Map original -> coarse.
    x_coarse = x_original * scale_x + left
    y_coarse = y_original * scale_y + top

    # Map coarse -> original.
    x_recovered = (x_coarse - left) / scale_x
    y_recovered = (y_coarse - top) / scale_y

    assert x_recovered == pytest.approx(x_original)
    assert y_recovered == pytest.approx(y_original)


def test_mismatched_dimensions():
    image = Image.new("RGB", (300, 200))
    mask = Image.new("L", (200, 300))

    with pytest.raises(ValueError):
        resize_and_pad(image, mask)


@pytest.mark.parametrize(
    "target_size",
    [
        (0, 100),
        (100, 0),
        (-1, 100),
    ],
)
def test_invalid_target_size(target_size):
    image, mask = make_sample()

    with pytest.raises(ValueError):
        resize_and_pad(image, mask, target_size)
