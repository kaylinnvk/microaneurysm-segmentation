"""Tests for mapping between original and coarse coordinates."""

import pytest
import torch

from src.data_processing.coordinates import (
    coarse_to_original,
    original_box_to_coarse,
    original_to_coarse,
    restore_probability_map,
)


@pytest.fixture
def metadata():
    """300 x 200 image resized to 100 x 67, padded to 100 x 100."""
    return {
        "original_size": (200, 300),
        "resized_size": (67, 100),
        "scale_x": 100 / 300,
        "scale_y": 67 / 200,
        "padding": (16, 0, 17, 0),
    }


def test_original_to_coarse(metadata):
    x, y = original_to_coarse(150, 100, metadata)

    assert x == pytest.approx(50)
    assert y == pytest.approx(49.5)


def test_round_trip_coordinates(metadata):
    original = (120, 80)

    coarse = original_to_coarse(*original, metadata)
    recovered = coarse_to_original(*coarse, metadata)

    assert recovered == pytest.approx(original)


def test_padding_is_rejected(metadata):
    with pytest.raises(ValueError):
        coarse_to_original(50, 5, metadata)


def test_original_box_mapping(metadata):
    box = original_box_to_coarse(
        (30, 40), patch_size=60, metadata=metadata
    )

    assert box == pytest.approx(
        (10, 29.4, 30, 49.5)
    )


def test_restore_probability_map(metadata):
    probs = torch.zeros((1, 100, 100))
    probs[:, 16:83, :] = 0.75
    probs[:, :16, :] = 1.0  # Padding should be discarded.

    restored = restore_probability_map(probs, metadata)

    assert restored.shape == (1, 200, 300)
    assert torch.allclose(
        restored,
        torch.full_like(restored, 0.75),
    )


def test_restore_2d_map(metadata):
    probs = torch.full((100, 100), 0.25)

    restored = restore_probability_map(probs, metadata)

    assert restored.shape == (200, 300)
    assert torch.allclose(
        restored,
        torch.full_like(restored, 0.25),
    )


def test_invalid_prediction_shape(metadata):
    probs = torch.zeros((1, 64, 64))

    with pytest.raises(ValueError):
        restore_probability_map(probs, metadata)


def test_augmented_metadata_cannot_restore_coordinates(metadata):
    metadata["spatially_augmented"] = True
    with pytest.raises(ValueError, match="spatially augmented"):
        restore_probability_map(torch.zeros(1, 100, 100), metadata)


def test_invalid_patch_coordinates(metadata):
    with pytest.raises(ValueError):
        original_box_to_coarse(
            (280, 50), patch_size=60, metadata=metadata
        )
