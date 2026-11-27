import pytest
import torch

from src.selection.features import (
    FEATURE_NAMES,
    binary_entropy,
    extract_patch_features,
    feature_matrix,
    logits_to_probabilities,
    validate_probability_map,
)


def test_feature_extraction_uses_xy_coordinates_and_fixed_order():
    probabilities = torch.full((1, 8, 8), 0.1)
    probabilities[0, 4:8, 4:8] = torch.tensor([
        [0.5, 0.6],
        [0.9, 1.0],
    ]).repeat(2, 2)

    records = extract_patch_features(
        probabilities,
        [(0, 0), (4, 4)],
        patch_size=4,
        threshold=0.5,
    )
    matrix = feature_matrix(records)

    assert matrix.shape == (2, len(FEATURE_NAMES))
    assert records[0].feature_names == FEATURE_NAMES
    assert records[1].coordinate == (4, 4)
    assert torch.isfinite(matrix).all()
    assert torch.allclose(matrix[0, 0], torch.tensor(0.1))
    assert torch.allclose(matrix[1, 0], torch.tensor(1.0))
    assert torch.allclose(matrix[1, 4], torch.tensor(12 / 16))


def test_feature_extraction_includes_low_probability_candidates():
    probabilities = torch.full((1, 8, 8), 0.01)
    records = extract_patch_features(
        probabilities,
        [(0, 0), (4, 4)],
        patch_size=4,
    )

    assert len(records) == 2
    assert torch.allclose(feature_matrix(records)[:, 0],
                          torch.tensor([0.01, 0.01]))


def test_entropy_is_zero_at_extreme_values_and_maximum_at_half():
    probabilities = torch.tensor([[[0.0, 0.5, 1.0]]])
    entropy = binary_entropy(probabilities)

    assert torch.allclose(
        entropy,
        torch.tensor([[[0.0, 0.693147, 0.0]]]),
        atol=1e-5,
    )


def test_logits_are_converted_to_probabilities():
    logits = torch.tensor([[[0.0, 1.0]]])
    probabilities = logits_to_probabilities(logits)

    assert torch.allclose(
        probabilities,
        torch.tensor([[[0.5, torch.sigmoid(torch.tensor(1.0))]]]),
    )
    validate_probability_map(probabilities)


@pytest.mark.parametrize("probabilities", [
    torch.tensor([0.5]),
    torch.tensor([[[-0.1]]]),
    torch.tensor([[[1.1]]]),
    torch.tensor([[[float("nan")]]]),
])
def test_invalid_probability_maps(probabilities):
    with pytest.raises(ValueError):
        validate_probability_map(probabilities)


def test_invalid_coordinate_and_duplicate_coordinate():
    probabilities = torch.zeros((1, 8, 8))

    with pytest.raises(ValueError):
        extract_patch_features(probabilities, [(5, 5)], 4)

    with pytest.raises(ValueError):
        extract_patch_features(probabilities, [(0, 0), (0, 0)], 4)
