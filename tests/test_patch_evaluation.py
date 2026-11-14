import torch

from src.evaluation.metrics import segmentation_metrics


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
