"""Unit tests for merging coarse and patch predictions."""

import pytest
import torch

from src.evaluation.merging import merge_patch_predictions


def test_no_selected_patches():
    coarse = torch.full((1, 8, 8), 0.2)
    patches = torch.empty((0, 1, 4, 4))

    merged = merge_patch_predictions(coarse, patches, [])

    assert torch.equal(merged, coarse)


def test_single_patch():
    coarse = torch.full((1, 8, 8), 0.2)
    patches = torch.full((1, 1, 4, 4), 0.8)

    merged = merge_patch_predictions(
        coarse, patches, [(2, 2)]
    )

    assert torch.allclose(merged[:, 2:6, 2:6], patches[0])
    assert merged[0, 0, 0].item() == pytest.approx(0.2)


def test_overlapping_patches():
    coarse = torch.zeros((1, 8, 8))

    patches = torch.stack([
        torch.full((1, 4, 4), 0.2),
        torch.full((1, 4, 4), 0.8),
    ])

    merged = merge_patch_predictions(
        coarse,
        patches,
        [(1, 1), (3, 3)],
    )

    # Overlap is rows 3:5, columns 3:5.
    assert torch.allclose(
        merged[:, 3:5, 3:5],
        torch.full((1, 2, 2), 0.5),
    )

    # Non-overlapping regions retain their respective predictions.
    assert merged[0, 1, 1].item() == pytest.approx(0.2)
    assert merged[0, 6, 6].item() == pytest.approx(0.8)


def test_patch_order_independence():
    coarse = torch.full((1, 8, 8), 0.1)

    patches = torch.stack([
        torch.full((1, 4, 4), 0.2),
        torch.full((1, 4, 4), 0.8),
    ])

    forward = merge_patch_predictions(
        coarse, patches, [(1, 1), (3, 3)]
    )

    reverse = merge_patch_predictions(
        coarse,
        patches.flip(0),
        [(3, 3), (1, 1)],
    )

    assert torch.allclose(forward, reverse)


def test_patch_at_image_boundary():
    coarse = torch.zeros((1, 8, 8))
    patches = torch.ones((1, 1, 4, 4))

    merged = merge_patch_predictions(
        coarse, patches, [(4, 4)]
    )

    assert torch.all(merged[:, 4:8, 4:8] == 1)


def test_invalid_coordinate_count():
    coarse = torch.zeros((1, 8, 8))
    patches = torch.ones((2, 1, 4, 4))

    with pytest.raises(ValueError):
        merge_patch_predictions(coarse, patches, [(0, 0)])


def test_out_of_bounds():
    coarse = torch.zeros((1, 8, 8))
    patches = torch.ones((1, 1, 4, 4))

    with pytest.raises(ValueError):
        merge_patch_predictions(coarse, patches, [(6, 6)])


def test_invalid_probability_range():
    coarse = torch.zeros((1, 8, 8))
    patches = torch.full((1, 1, 4, 4), 1.5)

    with pytest.raises(ValueError):
        merge_patch_predictions(coarse, patches, [(0, 0)])
