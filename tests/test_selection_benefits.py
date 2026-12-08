import pytest
import torch

from src.selection.benefits import (
    calculate_patch_benefit,
    calculate_patch_benefit_grid,
    calculate_patch_benefits_for_patches,
    lesion_counts,
)


def test_recovered_lesion_has_positive_benefit():
    coarse = torch.zeros((1, 8, 8))
    refined = torch.zeros((1, 8, 8))
    target = torch.zeros((1, 8, 8))
    target[:, 2:4, 2:4] = 1
    refined[:, 2:4, 2:4] = 1

    result = calculate_patch_benefit(
        (0, 0),
        coarse,
        refined,
        target,
        lambda_fp=1.0,
        threshold=0.5,
    )

    assert result.tp_coarse == 0
    assert result.tp_refined == 1
    assert result.fp_coarse == 0
    assert result.fp_refined == 0
    assert result.benefit == 1.0


def test_extra_false_positive_is_penalized():
    coarse = torch.zeros((1, 8, 8))
    refined = torch.zeros((1, 8, 8))
    refined[:, 1:3, 1:3] = 1
    target = torch.zeros((1, 8, 8))

    result = calculate_patch_benefit(
        (0, 0),
        coarse,
        refined,
        target,
        lambda_fp=2.0,
        threshold=0.5,
    )

    assert result.tp_coarse == 0
    assert result.tp_refined == 0
    assert result.fp_coarse == 0
    assert result.fp_refined == 1
    assert result.benefit == -2.0


def test_both_recovery_and_extra_false_positive():
    coarse = torch.zeros((8, 8))
    refined = torch.zeros((8, 8))
    target = torch.zeros((8, 8))
    target[2:4, 2:4] = 1
    refined[2:4, 2:4] = 1
    refined[6:8, 6:8] = 1

    result = calculate_patch_benefit(
        (0, 0),
        coarse,
        refined,
        target,
        lambda_fp=0.5,
    )

    assert result.tp_refined == 1
    assert result.fp_refined == 1
    assert result.benefit == 0.5


def test_empty_ground_truth_patch_handles_false_predictions():
    probabilities = torch.zeros((8, 8))
    probabilities[1:3, 1:3] = 0.9
    target = torch.zeros((8, 8))

    tp, fp = lesion_counts(probabilities, target)

    assert tp == 0
    assert fp == 1


def test_benefit_grid_slices_exact_regions():
    coarse = torch.zeros((8, 8))
    refined = torch.zeros((8, 8))
    target = torch.zeros((8, 8))
    target[4:6, 4:6] = 1
    refined[4:6, 4:6] = 1

    benefits = calculate_patch_benefit_grid(
        coarse_probabilities=coarse,
        refined_probabilities=refined,
        target=target,
        coordinates=[(0, 0), (4, 4)],
        patch_size=4,
    )

    assert len(benefits) == 2
    assert benefits[0].benefit == 0.0
    assert benefits[1].benefit == 1.0
    assert benefits[1].coordinate == (4, 4)


def test_batched_patch_benefits_match_individual_calculation():
    coarse = torch.zeros((1, 12, 12))
    coarse[:, 3:5, 3:5] = 0.9
    target = torch.zeros((1, 12, 12))
    target[:, 3:5, 3:5] = 1
    coordinates = [(0, 0), (2, 2), (6, 6)]
    refined = torch.zeros((len(coordinates), 1, 4, 4))
    refined[1, 0, 1:3, 1:3] = 0.9
    refined[2, 0, 0:2, 0:2] = 0.9
    progress = []

    actual = calculate_patch_benefits_for_patches(
        coarse,
        refined,
        target,
        coordinates,
        patch_size=4,
        lambda_fp=1.5,
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    expected = []
    for prediction, (x, y) in zip(refined, coordinates):
        region = (slice(y, y + 4), slice(x, x + 4))
        expected.append(
            calculate_patch_benefit(
                (x, y),
                coarse[:, region[0], region[1]],
                prediction,
                target[:, region[0], region[1]],
                lambda_fp=1.5,
            )
        )

    assert actual == expected
    assert progress[-1] == (3, 3)


@pytest.mark.parametrize("lambda_fp", [-1.0, float("nan")])
def test_invalid_false_positive_penalty(lambda_fp):
    with pytest.raises(ValueError):
        calculate_patch_benefit(
            (0, 0),
            torch.zeros((4, 4)),
            torch.zeros((4, 4)),
            torch.zeros((4, 4)),
            lambda_fp=lambda_fp,
        )


def test_invalid_grid_region():
    with pytest.raises(ValueError):
        calculate_patch_benefit_grid(
            torch.zeros((8, 8)),
            torch.zeros((8, 8)),
            torch.zeros((8, 8)),
            coordinates=[(6, 6)],
            patch_size=4,
        )
