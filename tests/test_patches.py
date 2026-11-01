"""Unit tests for original-resolution patch operations."""

import pytest
import torch

from src.data_processing.patches import (
    extract_patch,
    generate_patch_coordinates,
    sample_training_coordinates,
)


def test_grid_covers_image_edges():
    coords = generate_patch_coordinates(
        (600, 1000), patch_size=256, stride=128
    )

    assert (0, 0) in coords
    assert (1000 - 256, 600 - 256) in coords

    assert len(coords) == len(set(coords))

    for x, y in coords:
        assert 0 <= x <= 1000 - 256
        assert 0 <= y <= 600 - 256


def test_patch_extraction():
    image = torch.arange(3 * 400 * 500).reshape(3, 400, 500)

    patch = extract_patch(image, (100, 50), patch_size=128)

    assert patch.shape == (3, 128, 128)
    assert torch.equal(
        patch, image[:, 50:178, 100:228]
    )


def test_mask_patch():
    mask = torch.zeros((1, 512, 512))
    mask[:, 200:205, 300:305] = 1

    patch = extract_patch(mask, (256, 128))

    assert patch.shape == (1, 256, 256)
    assert patch.sum() == 25


def test_positive_patch_sampling():
    mask = torch.zeros((1, 512, 512))
    mask[:, 30:35, 30:35] = 1

    coords = generate_patch_coordinates(
        (512, 512), patch_size=128, stride=128
    )

    selected = sample_training_coordinates(
        mask,
        coords,
        num_patches=4,
        positive_fraction=0.5,
        patch_size=128,
    )

    assert len(selected) == 4
    assert len(set(selected)) == 4

    positives = sum(
        torch.any(extract_patch(mask, c, 128) > 0).item()
        for c in selected
    )
    assert positives >= 1


def test_sampling_is_reproducible():
    mask = torch.zeros((1, 512, 512))
    coords = generate_patch_coordinates(
        (512, 512), patch_size=128, stride=128
    )

    args = (mask, coords)
    a = sample_training_coordinates(
        *args, num_patches=5, patch_size=128, seed=42
    )
    b = sample_training_coordinates(
        *args, num_patches=5, patch_size=128, seed=42
    )

    assert a == b


def test_invalid_patch_coordinate():
    image = torch.zeros((3, 400, 400))

    with pytest.raises(ValueError):
        extract_patch(image, (300, 300), patch_size=256)


def test_invalid_grid():
    with pytest.raises(ValueError):
        generate_patch_coordinates(
            (100, 100), patch_size=256
        )


def test_invalid_stride():
    with pytest.raises(ValueError):
        generate_patch_coordinates(
            (512, 512), patch_size=256, stride=300
        )
