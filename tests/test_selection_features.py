import pytest
import torch

from src.selection.features import (
    FEATURE_NAMES,
    _patch_quantile,
    binary_entropy,
    extract_patch_features,
    feature_matrix,
    logits_to_probabilities,
    validate_probability_map,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_patch_quantile_matches_full_sort(dtype):
    generator = torch.Generator().manual_seed(42)
    pixels = torch.randint(0, 256, (5, 256 * 256), generator=generator).to(dtype) / 255
    for quantile in (0.0, 0.1, 0.5, 0.9, 0.999, 1.0):
        expected = torch.quantile(pixels, quantile, dim=1)
        torch.testing.assert_close(
            _patch_quantile(pixels, quantile), expected, rtol=0, atol=0,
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


def test_batched_feature_extraction_matches_individual_patch_values():
    probabilities = torch.linspace(0.01, 0.99, 12 * 10).reshape(1, 12, 10)
    coordinates = [(0, 0), (3, 2), (6, 6)]
    patch_size = 4
    entropy = binary_entropy(probabilities)

    records = extract_patch_features(
        probabilities,
        coordinates,
        patch_size,
        threshold=0.4,
        percentile=75.0,
    )

    expected = []
    for x, y in coordinates:
        region = probabilities[0, y : y + patch_size, x : x + patch_size]
        entropy_region = entropy[0, y : y + patch_size, x : x + patch_size]
        expected.append(
            torch.stack(
                (
                    region.max(),
                    region.mean(),
                    region.std(unbiased=False),
                    torch.quantile(region.flatten(), 0.75),
                    (region > 0.4).to(region.dtype).mean(),
                    entropy_region.mean(),
                    entropy_region.max(),
                )
            )
        )

    assert torch.allclose(feature_matrix(records), torch.stack(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_batched_feature_extraction_runs_on_cuda():
    probabilities = torch.linspace(0.01, 0.99, 12 * 10, device="cuda").reshape(
        1, 12, 10
    )
    records = extract_patch_features(
        probabilities,
        [(0, 0), (3, 2), (6, 6)],
        patch_size=4,
    )

    matrix = feature_matrix(records)

    assert matrix.device.type == "cuda"
    assert torch.isfinite(matrix).all()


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
