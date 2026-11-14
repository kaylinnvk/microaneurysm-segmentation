import torch

from src.evaluation.metrics import (
    SegmentationMetricsAccumulator,
    segmentation_metrics,
    segmentation_metrics_variable,
)


def test_pixel_and_lesion_metrics_one_to_one():
    truth = torch.zeros(2, 1, 12, 12)
    truth[0, 0, 1:3, 1:3] = 1
    truth[0, 0, 7:9, 7:9] = 1
    pred = truth.float().clone()
    pred[0, 0, 4:6, 4:6] = 0.9
    metrics = segmentation_metrics(pred, truth, 0.5)
    assert metrics["dice"] < 1
    assert metrics["lesion_sensitivity"] == 1
    assert metrics["false_positives_per_image"] == 0.5
    assert metrics["empty_image_false_positives"] == 0


def test_empty_images_are_stable():
    metrics = segmentation_metrics(torch.zeros(2, 1, 8, 8), torch.zeros(2, 1, 8, 8))
    assert metrics["dice"] == 1
    assert metrics["iou"] == 1
    assert metrics["lesion_sensitivity"] == 1


def test_incremental_metrics_match_variable_size_reference():
    target_a = torch.zeros(1, 9, 11)
    target_a[0, 1:3, 1:3] = 1
    target_b = torch.zeros(1, 13, 7)
    probs_a = target_a.float().clone()
    probs_a[0, 6:8, 7:9] = 0.8
    probs_b = torch.zeros_like(target_b)
    probs_b[0, 2:4, 2:4] = 0.9

    expected = segmentation_metrics_variable(
        [probs_a, probs_b], [target_a, target_b], threshold=0.5
    )
    accumulator = SegmentationMetricsAccumulator(threshold=0.5)
    per_image = [
        accumulator.update(probs_a, target_a),
        accumulator.update(probs_b, target_b),
    ]

    assert accumulator.compute() == expected
    assert per_image[0] == segmentation_metrics(probs_a[None], target_a[None], 0.5)
    assert per_image[1] == segmentation_metrics(probs_b[None], target_b[None], 0.5)
