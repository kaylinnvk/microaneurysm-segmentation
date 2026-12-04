import numpy as np
import torch

from src.evaluation.metrics import (
    SegmentationMetricsAccumulator,
    SegmentationMetricTarget,
    _components,
    _maximum_cardinality_matching,
    _maximum_matches,
    segmentation_metrics,
    segmentation_metrics_variable,
)


def _reference_components(mask):
    import cv2

    count, labels, _, _ = cv2.connectedComponentsWithStats(
        mask.astype("uint8"), connectivity=8
    )
    return [labels == label for label in range(1, count)]


def _reference_match(predicted, truth):
    edges = [[j for j, gt in enumerate(truth) if np.any(pred & gt)]
             for pred in predicted]
    assigned = [-1] * len(truth)

    def augment(pred_index, visited):
        for truth_index in edges[pred_index]:
            if truth_index in visited:
                continue
            visited.add(truth_index)
            if assigned[truth_index] < 0 or augment(assigned[truth_index], visited):
                assigned[truth_index] = pred_index
                return True
        return False

    return sum(augment(index, set()) for index in range(len(predicted)))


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

    prepared = SegmentationMetricTarget.from_tensor(target_a)
    for probs in (probs_a, 1 - probs_a):
        expected_image = segmentation_metrics(probs[None], target_a[None], 0.5)
        assert accumulator.update(probs, prepared) == expected_image


def test_compact_overlap_matching_matches_previous_implementation():
    rng = np.random.default_rng(23)
    for _ in range(20):
        pred = rng.random((14, 17)) > 0.78
        truth = rng.random((14, 17)) > 0.82
        pred_components = _reference_components(pred)
        truth_components = _reference_components(truth)
        pred_labels, pred_count = _components(pred)
        truth_labels, truth_count = _components(truth)
        assert (pred_count, truth_count) == (
            len(pred_components), len(truth_components)
        )
        assert _maximum_matches(
            pred_labels, pred_count, truth_labels, truth_count
        ) == _reference_match(pred_components, truth_components)


def test_one_predicted_component_can_overlap_multiple_truth_components():
    pred = np.zeros((3, 9), dtype=np.int32)
    pred[1, 1:8] = 1
    truth = np.zeros_like(pred)
    truth[1, 1:3] = 1
    truth[1, 6:8] = 2
    assert _maximum_matches(pred, 1, truth, 2) == 1


def test_multiple_predicted_components_overlapping_one_truth_component():
    pred = np.zeros((5, 9), dtype=np.int32)
    pred[1, 1:3] = 1
    pred[3, 6:8] = 2
    truth = np.zeros_like(pred)
    truth[1:4, 1:8] = 1
    assert _maximum_matches(pred, 2, truth, 1) == 1


def test_matching_finds_maximum_where_greedy_can_fail():
    # Matching p0->g0 first blocks p1; the augmenting path rematches p0->g1.
    assert _maximum_cardinality_matching([[0, 1], [0]], truth_count=2) == 2


def test_empty_components_match_zero():
    labels = np.zeros((4, 6), dtype=np.int32)
    assert _maximum_matches(labels, 0, labels, 0) == 0
    assert _maximum_matches(labels, 0, labels, 1) == 0


def test_thousands_of_components_use_one_compact_label_map():
    mask = np.zeros((384, 384), dtype=np.uint8)
    mask[::3, ::3] = 1
    labels, component_count = _components(mask)
    assert component_count > 10_000
    assert isinstance(labels, np.ndarray)
    assert labels.shape == mask.shape
    assert labels.nbytes <= mask.size * np.dtype(np.int32).itemsize


def test_thousands_of_isolated_predictions_have_no_false_component_matches():
    prediction = torch.zeros((1, 1, 384, 384))
    prediction[0, 0, ::3, ::3] = 1
    metrics = segmentation_metrics(prediction, torch.zeros_like(prediction))
    assert metrics["lesion_sensitivity"] == 1
    assert metrics["false_positives_per_image"] > 10_000
    assert metrics["empty_image_false_positives"] > 10_000
