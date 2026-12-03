"""Synthetic tests for coarse-versus-refined integrated evaluation."""

import pytest
import torch

from src.evaluation.integrated import IntegratedMetricsAccumulator


def _evaluate(coarse, refined, target):
    metrics = IntegratedMetricsAccumulator(threshold=0.5)
    per_image = metrics.update(coarse, refined, target)
    return per_image, metrics.compute()


def test_perfect_prediction_has_perfect_coarse_and_refined_metrics():
    target = torch.tensor([[[0, 1], [0, 0]]], dtype=torch.float32)
    _, report = _evaluate(target, target, target)
    assert report["coarse_only"]["dice"] == 1.0
    assert report["refined"]["lesion_sensitivity"] == 1.0
    assert report["delta_refined_minus_coarse"]["dice"] == 0.0


def test_missed_and_false_positive_lesions_are_reported():
    target = torch.zeros(1, 5, 5)
    target[:, 1, 1] = 1
    coarse = torch.zeros_like(target)
    refined = torch.zeros_like(target)
    refined[:, 3, 3] = 1
    per_image, report = _evaluate(coarse, refined, target)
    assert per_image["coarse"]["lesion_sensitivity"] == 0.0
    assert per_image["refined"]["lesion_sensitivity"] == 0.0
    assert per_image["refined"]["false_positives_per_image"] == 1.0
    assert report["false_positives_per_image_reduction"] == -1.0


def test_empty_ground_truth_and_empty_predictions_follow_existing_convention():
    empty = torch.zeros(1, 3, 3)
    _, report = _evaluate(empty, empty, empty)
    assert report["coarse_only"]["dice"] == 1.0
    assert report["refined"]["empty_images"] == 1
    assert report["refined"]["false_positives_per_image"] == 0.0


def test_refinement_can_improve_or_worsen_aggregate_metrics():
    target = torch.zeros(1, 4, 4)
    target[:, 1, 1] = 1
    coarse = torch.zeros_like(target)
    improved = target.clone()
    _, improvement = _evaluate(coarse, improved, target)
    assert improvement["delta_refined_minus_coarse"]["dice"] > 0

    worsened = target.clone()
    worsened[:, 3, 3] = 1
    _, worsening = _evaluate(target, worsened, target)
    assert worsening["delta_refined_minus_coarse"]["dice"] < 0
    assert worsening["delta_refined_minus_coarse"]["false_positives_per_image"] > 0


def test_shape_mismatch_is_rejected_before_aggregation():
    accumulator = IntegratedMetricsAccumulator()
    with pytest.raises(ValueError, match="identical shapes"):
        accumulator.update(torch.zeros(1, 3, 3), torch.zeros(1, 3, 3), torch.zeros(1, 2, 3))
