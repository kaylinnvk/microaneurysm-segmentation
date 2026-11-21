import pytest
import torch

from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.evaluation.valid_region_metrics import (
    ValidRegionMetricsAccumulator,
    estimate_retinal_fov,
)


@pytest.mark.parametrize("threshold", [0, 0.5, 1])
def test_all_one_region_exactly_matches_original_metrics(threshold):
    probabilities = torch.tensor([[[0.8, 0.2, 0.7], [0.1, 0.9, 0.2]]])
    target = torch.tensor([[[1, 0, 0], [0, 1, 0]]], dtype=torch.float32)
    baseline = SegmentationMetricsAccumulator(threshold)
    baseline.update(probabilities, target)
    restricted = ValidRegionMetricsAccumulator(threshold)
    restricted.update(probabilities, target, torch.ones_like(target))
    assert {
        key: restricted.compute()[key] for key in baseline.compute()
    } == baseline.compute()


def test_threshold_zero_is_applied_before_region_mask():
    probabilities = torch.zeros(1, 2, 2)
    target = torch.zeros(1, 2, 2)
    region = torch.tensor([[[1, 0], [0, 1]]])
    accumulator = ValidRegionMetricsAccumulator(threshold=0)
    row = accumulator.update(probabilities, target, region)
    assert row["predicted_pixels"] == 4
    assert row["excluded_predicted_pixels"] == 2
    assert row["fp"] == 2
    # Diagonal pixels form one component under the existing 8-connectivity.
    assert accumulator.compute()["false_positives_per_image"] == 1


def test_zero_valid_region_is_explicitly_skipped():
    accumulator = ValidRegionMetricsAccumulator()
    row = accumulator.update(
        torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.zeros(1, 2, 2)
    )
    summary = accumulator.compute()
    assert row["available"] is False
    assert row["skip_reason"] == "zero_valid_pixels"
    assert summary["available"] is False
    assert summary["dice"] is None
    assert summary["skipped_images"] == 1


def test_restricted_update_does_not_mutate_shared_inputs():
    probability = torch.tensor([[[0.2, 0.8], [0.6, 0.1]]])
    target = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.float32)
    region = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    original = [value.clone() for value in (probability, target, region)]
    ValidRegionMetricsAccumulator().update(probability, target, region)
    assert all(
        torch.equal(value, saved)
        for value, saved in zip((probability, target, region), original)
    )


@pytest.mark.parametrize(
    "bad_mask",
    [
        torch.tensor([[[0.0, 0.5], [1.0, 1.0]]]),
        torch.tensor([[[0.0, float("nan")], [1.0, 1.0]]]),
        torch.zeros(1, 2),
        torch.zeros(2, 2, 2),
        torch.tensor([[[0.0, float("inf")], [1.0, 1.0]]]),
    ],
)
def test_invalid_region_masks_are_rejected(bad_mask):
    with pytest.raises(ValueError):
        ValidRegionMetricsAccumulator().update(
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2), bad_mask
        )


def test_fov_estimation_uses_uint8_scale_and_strict_threshold():
    rgb = torch.zeros(3, 1, 3)
    rgb[:, 0, 0] = 13
    rgb[:, 0, 1] = 14
    rgb[:, 0, 2] = 12
    normalized = rgb / 255
    assert estimate_retinal_fov(normalized).tolist() == [[False, True, False]]


def test_ground_truth_and_probability_shapes_must_match_exactly():
    with pytest.raises(ValueError, match="shapes must match"):
        ValidRegionMetricsAccumulator().update(
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 3), torch.ones(1, 2, 2)
        )


def test_uint8_scale_round_trip_covers_every_possible_intensity():
    rgb = torch.arange(256, dtype=torch.float32).view(1, 16, 16).repeat(3, 1, 1)
    before = rgb.clone() / 255
    actual = estimate_retinal_fov(before)
    assert torch.equal(actual, rgb.amax(dim=0) > 13)
    assert torch.equal(before, rgb / 255)


def test_dataset_original_rgb_scale_matches_decoded_uint8(tmp_path):
    import csv

    import numpy as np
    from PIL import Image

    from src.data_processing.datasets import RetinalDataset

    rgb = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    Image.fromarray(rgb).save(tmp_path / "image.png")
    Image.new("L", (16, 16), 0).save(tmp_path / "mask.png")
    manifest = tmp_path / "data/splits/ddr/valid.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["image_id", "image_path", "mask_path"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_id": "scale", "image_path": "image.png", "mask_path": "mask.png"}
        )
    sample = RetinalDataset("ddr", "valid", mode="original", root=tmp_path)[0]
    restored = (
        torch.round(sample["image"] * 255).to(torch.uint8).permute(1, 2, 0).numpy()
    )
    assert np.array_equal(restored, rgb)
    assert np.array_equal(
        estimate_retinal_fov(sample["image"]).numpy(), rgb.max(axis=2) > 13
    )


def test_mask_excludes_outside_tp_fp_and_fn_and_preserves_inside_counts():
    target = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.float32)
    probability = torch.tensor([[1, 0, 1], [1, 0, 1]], dtype=torch.float32)
    region = torch.tensor([[0, 0, 0], [1, 1, 1]])
    accumulator = ValidRegionMetricsAccumulator()
    row = accumulator.update(probability, target, region)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 1)
    assert row["dice"] == 0.5
    assert row["excluded_ground_truth_pixels"] == 2
    assert row["excluded_ground_truth_pixel_percentage"] == 50
    assert row["excluded_predicted_pixels"] == 2


def test_lesions_are_recomputed_after_boundary_masking():
    truth = torch.zeros(3, 9)
    truth[1, 1:8] = 1
    probability = torch.zeros_like(truth)
    probability[1, 1:4] = 1
    region = torch.ones_like(truth)
    region[:, 4] = 0
    original = SegmentationMetricsAccumulator().update(probability, truth)
    restricted = ValidRegionMetricsAccumulator().update(probability, truth, region)
    assert original["lesion_sensitivity"] == 1
    assert restricted["lesion_sensitivity"] == 0.5
    assert restricted["excluded_ground_truth_pixels"] == 1


def test_outside_only_annotation_becomes_empty_inside_region():
    truth = torch.tensor([[1, 0, 0]], dtype=torch.float32)
    probability = torch.tensor([[1, 0, 1]], dtype=torch.float32)
    row = ValidRegionMetricsAccumulator().update(
        probability, truth, torch.tensor([[0, 1, 1]])
    )
    assert row["empty_images"] == 1
    assert row["empty_image_false_positives"] == 1
    assert row["lesion_sensitivity"] == 1
    assert row["dice"] == 0


def test_zero_region_does_not_dilute_evaluated_image_denominators():
    accumulator = ValidRegionMetricsAccumulator()
    accumulator.update(torch.ones(2, 2), torch.zeros(2, 2), torch.zeros(2, 2))
    accumulator.update(torch.ones(2, 2), torch.zeros(2, 2), torch.ones(2, 2))
    result = accumulator.compute()
    assert result["image_count"] == 2
    assert result["evaluated_images"] == result["skipped_images"] == 1
    assert result["false_positives_per_image"] == 1
    assert result["empty_images"] == 1
    assert result["excluded_ground_truth_pixel_percentage"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probabilities_rejected_without_accumulating(value):
    accumulator = ValidRegionMetricsAccumulator()
    with pytest.raises(ValueError):
        accumulator.update(
            torch.full((2, 2), value), torch.zeros(2, 2), torch.ones(2, 2)
        )
    assert accumulator.compute()["image_count"] == 0


@pytest.mark.parametrize("value", [0.5, float("nan"), float("inf")])
def test_invalid_annotation_values_rejected(value):
    with pytest.raises(ValueError):
        ValidRegionMetricsAccumulator().update(
            torch.zeros(2, 2), torch.full((2, 2), value), torch.ones(2, 2)
        )


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(1, 2, 2),
        torch.full((3, 2, 2), float("nan")),
        torch.full((3, 2, 2), 14, dtype=torch.uint8),
        torch.full((3, 2, 2), -1.0),
    ],
)
def test_invalid_fov_image_representation_rejected(image):
    with pytest.raises(ValueError):
        estimate_retinal_fov(image)
