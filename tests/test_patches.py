"""Unit tests for original-resolution patch operations."""

import random

import pytest
import torch

from src.data_processing.patches import (
    extract_patch,
    generate_patch_coordinates,
    sample_training_coordinates,
)


def _reference_sample_training_coordinates(
    mask, coordinates, num_patches, positive_fraction=0.5, patch_size=256, seed=42
):
    """Pre-integral-image implementation retained as an equivalence oracle."""
    positive = []
    negative = []
    for coordinate in coordinates:
        patch = extract_patch(mask, coordinate, patch_size)
        if torch.any(patch > 0).item():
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
    if len(selected) < count:
        chosen = set(selected)
        remaining = [c for c in positive + negative if c not in chosen]
        selected.extend(remaining[:count - len(selected)])
    rng.shuffle(selected)
    return selected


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


@pytest.mark.parametrize("mask_kind", ["empty", "positive"])
def test_integral_sampling_matches_original_with_edge_coordinates(mask_kind):
    height, width, patch_size = 19, 23, 8
    mask = torch.zeros((1, height, width), dtype=torch.float32)
    if mask_kind == "positive":
        mask[0, 0, 0] = 0.25
        mask[0, height - 1, width - 1] = 1
        mask[0, 10, 12] = 0.01
    coordinates = generate_patch_coordinates(
        (height, width), patch_size=patch_size, stride=6
    )
    assert (width - patch_size, height - patch_size) in coordinates

    expected = _reference_sample_training_coordinates(
        mask, coordinates, num_patches=7, positive_fraction=0.6,
        patch_size=patch_size, seed=123,
    )
    actual = sample_training_coordinates(
        mask, coordinates, num_patches=7, positive_fraction=0.6,
        patch_size=patch_size, seed=123,
    )
    assert actual == expected


def test_integral_sampling_matches_original_for_all_candidates_and_seed():
    mask = torch.zeros((1, 17, 21), dtype=torch.float32)
    mask[0, 15, 19] = 2
    coordinates = generate_patch_coordinates((17, 21), patch_size=8, stride=5)
    for seed in (0, 42, 1234):
        assert sample_training_coordinates(
            mask, coordinates, len(coordinates), 0.5, patch_size=8, seed=seed
        ) == _reference_sample_training_coordinates(
            mask, coordinates, len(coordinates), 0.5, patch_size=8, seed=seed
        )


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
