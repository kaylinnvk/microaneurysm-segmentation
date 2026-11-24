import csv
import json
import math

import numpy as np
import pytest
import torch
import yaml

from src.evaluation.paper_evaluation_reporting import write_evaluation_report
from src.evaluation.paper_patch_unet import (
    EvaluationSample,
    decode_annotation,
    evaluate_predictions,
)


def _sample(probability, target, image_id="image", **kwargs):
    probability, target = np.asarray(probability), np.asarray(target)
    return EvaluationSample(image_id, probability, target, target.shape[-2:], **kwargs)


def _evaluate(samples, **kwargs):
    settings = {"dataset": "ddr", "split": "valid", "checkpoint_id": "synthetic"}
    return evaluate_predictions(samples, **(settings | kwargs))


@pytest.mark.parametrize(
    ("pred", "truth", "counts", "scores"),
    [
        ([1, 0, 0, 1], [1, 0, 0, 1], (2, 0, 2, 0), (1, 1, 1, 1, 1)),
        ([0, 0, 0, 0], [1, 0, 0, 1], (0, 0, 2, 2), (0, 0, math.nan, 0, 0.5)),
        ([0, 1, 0, 0], [1, 0, 0, 0], (0, 1, 2, 1), (0, 0, 0, 0, 0.5)),
        ([1, 1, 0, 0], [1, 0, 1, 0], (1, 1, 1, 1), (0.5, 1 / 3, 0.5, 0.5, 0.5)),
        ([0, 0, 0, 0], [0, 0, 0, 0], (0, 0, 4, 0), (math.nan, math.nan, math.nan, math.nan, 1)),
        ([1, 0, 0, 0], [0, 0, 0, 0], (0, 1, 3, 0), (0, 0, 0, math.nan, 0.75)),
    ],
)
def test_pixel_metrics_and_undefined_cases(pred, truth, counts, scores):
    result = _evaluate([_sample([pred], [truth])])
    pixel = result["per_image"][0]["pixel"]
    assert tuple(pixel[key] for key in ("tp", "fp", "tn", "fn")) == counts
    for key, expected in zip(("dice", "iou", "precision", "recall", "accuracy"), scores, strict=True):
        pooled = result["full_image"]["pooled"][key]
        macro = result["full_image"]["macro"][key]
        if math.isnan(expected):
            assert math.isnan(pixel[key]) and math.isnan(pooled)
            assert math.isnan(macro["mean"]) and math.isnan(macro["median"]) and math.isnan(macro["std"])
            assert macro["contributing_images"] == 0
            assert macro["excluded_images"] == 1
        else:
            assert pixel[key] == pooled == expected
            assert macro["contributing_images"] == 1
            assert macro["excluded_images"] == 0


def test_pooled_and_macro_include_different_contributions():
    samples = [
        _sample([[1]], [[1]], "perfect"),
        _sample([[1, 1, 0, 0]], [[1, 0, 1, 1]], "mixed"),
        _sample([[0, 0]], [[0, 0]], "empty"),
    ]
    summary = _evaluate(iter(samples))["full_image"]
    pooled = summary["pooled"]
    assert tuple(pooled[key] for key in ("tp", "fp", "tn", "fn")) == (2, 1, 2, 2)
    assert pooled["dice"] == 4 / 7
    np.testing.assert_allclose(
        [summary["macro"]["dice"][key] for key in ("mean", "median", "std")],
        [0.7, 0.7, 0.3],
    )
    assert summary["macro"]["dice"]["contributing_images"] == 2
    assert summary["macro"]["dice"]["excluded_images"] == 1
    assert summary["macro"]["accuracy"]["contributing_images"] == 3


def test_threshold_sweep_includes_ties_without_a_second_sigmoid():
    result = _evaluate(
        [_sample([[0.4, 0.5, 0.6, 0.8]], [[0, 1, 0, 1]])],
        thresholds=[0.75, 0.5, 0.25, 0.5],
    )
    assert result["config"]["threshold"] == 0.5
    assert result["config"]["threshold_comparator"] == ">="
    pixel = result["per_image"][0]["pixel"]
    assert (pixel["tp"], pixel["fp"], pixel["tn"], pixel["fn"]) == (2, 1, 1, 0)
    assert result["full_image"]["lesions"]["any_overlap"]["detected_ground_truth_lesions"] == 2
    high, middle, low = result["threshold_analysis"]
    assert [row["threshold"] for row in (high, middle, low)] == [0.75, 0.5, 0.25]
    assert [row["dice"] for row in (high, middle, low)] == [2 / 3, 0.8, 2 / 3]
    assert high["precision"] == 1 and high["recall"] == 0.5
    assert middle["any_overlap_lesion_sensitivity"] == 1
    assert middle["one_to_one_lesion_sensitivity"] == 0.5
    assert low["one_to_one_false_positives_per_image"] == 0


@pytest.mark.parametrize(("dataset", "split"), [("ddr", "test"), ("idrid", "valid"), ("ddr", "train")])
def test_threshold_sensitivity_rejects_nonvalidation_cohorts(dataset, split):
    with pytest.raises(ValueError, match="DDR validation"):
        _evaluate([], dataset=dataset, split=split, thresholds=[0.5])


@pytest.mark.parametrize("threshold", [math.nan, math.inf, -0.01, 1.01])
def test_invalid_thresholds_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        _evaluate([], threshold=threshold)


def _lesions(pred, truth):
    return _evaluate([_sample(pred, truth)])["full_image"]["lesions"]


def test_lesion_components_use_eight_connectivity_and_one_pixel_overlap():
    diagonal = np.eye(3, dtype=bool)
    exact = _lesions(diagonal, diagonal)
    assert exact["any_overlap"]["ground_truth_lesions"] == 1
    assert exact["one_to_one"]["matched_lesions"] == 1

    partial = _lesions([[1, 1, 0]], [[0, 1, 1]])
    assert partial["any_overlap"]["lesion_sensitivity"] == 1
    assert partial["one_to_one"]["matched_lesions"] == 1
    disjoint = _lesions([[1, 0, 0]], [[0, 0, 1]])
    assert disjoint["any_overlap"]["detected_ground_truth_lesions"] == 0
    assert disjoint["one_to_one"]["unmatched_ground_truth_lesions"] == 1
    assert disjoint["one_to_one"]["unmatched_predicted_components"] == 1


def test_many_to_one_and_one_to_many_protocols_are_distinct():
    separate = [[1, 0, 0, 0, 1]]
    joined = [[1, 1, 1, 1, 1]]
    merged = _lesions(joined, separate)
    assert merged["any_overlap"]["detected_ground_truth_lesions"] == 2
    assert merged["one_to_one"]["matched_lesions"] == 1
    assert merged["one_to_one"]["unmatched_ground_truth_lesions"] == 1
    split = _lesions(separate, joined)
    assert split["any_overlap"]["predicted_components"] == 2
    assert split["any_overlap"]["unmatched_predicted_components"] == 0
    assert split["one_to_one"]["unmatched_predicted_components"] == 1


def test_one_to_one_finds_maximum_when_first_overlap_choice_blocks_a_match():
    truth, pred = np.zeros((4, 5), dtype=bool), np.zeros((4, 5), dtype=bool)
    truth[0, 1:5] = truth[3, 1] = True
    pred[:, 1] = pred[0, 4] = True
    result = _lesions(pred, truth)["one_to_one"]
    assert result["ground_truth_lesions"] == result["predicted_components"] == 2
    assert result["matched_lesions"] == 2
    assert result["unmatched_ground_truth_lesions"] == result["unmatched_predicted_components"] == 0


def test_empty_lesions_and_false_positives_per_image_include_entire_cohort():
    samples = [
        _sample([[0]], [[0]], "empty"),
        _sample([[1, 0, 1]], [[0, 0, 0]], "two-fp"),
        _sample([[1, 0]], [[0, 0]], "one-fp"),
    ]
    result = _evaluate(samples)
    for protocol, metrics in result["full_image"]["lesions"].items():
        assert math.isnan(metrics["lesion_sensitivity"])
        assert metrics["false_positives_per_image"] == 1
        assert metrics["unmatched_predicted_components"] == 3
        assert result["per_image"][0]["lesions"][protocol]["predicted_components"] == 0


def test_reconstructed_marker_crossing_two_patch_boundaries_is_one_lesion():
    canvas = np.zeros((300, 301), dtype=np.float32)
    canvas[254:259, 253:260] = 0.75
    sample = _sample(canvas[None], canvas > 0)
    result = _evaluate([sample])["full_image"]
    assert result["pooled"]["tp"] == 35
    assert result["lesions"]["one_to_one"]["matched_lesions"] == 1
    assert result["lesions"]["any_overlap"]["ground_truth_lesions"] == 1


def test_crop_diagnostic_does_not_exclude_zero_filled_original_pixels():
    probability = np.zeros((4, 6), dtype=np.float32)
    probability[0, 2] = 0.5
    target = np.zeros_like(probability)
    target[0, 2] = target[3, 0] = 1
    sample = _sample(probability, target, crop_box=(2, 0, 5, 3))
    result = _evaluate([sample])
    pixel = result["full_image"]["pooled"]
    support = result["per_image"][0]["crop_support"]
    assert (pixel["tp"], pixel["tn"], pixel["fn"]) == (1, 22, 1)
    assert support == result["crop_support"]
    assert support["support_pixels"] == 9
    assert support["gt_positive_outside_support"] == 1
    assert support["gt_positive_outside_support_percentage"] == 50
    zero_threshold = _evaluate([sample], threshold=0)["full_image"]["pooled"]
    assert (zero_threshold["tp"], zero_threshold["fp"]) == (2, 22)


def test_optional_fov_diagnostic_does_not_replace_primary_results():
    sample = _sample(
        [[0.5, 0]], [[1, 1]], original_rgb=torch.tensor([[14, 13]] * 3).reshape(3, 1, 2) / 255,
    )
    empty_fov = _sample([[0]], [[0]], "dark", original_rgb=torch.zeros(3, 1, 1))
    result = _evaluate([sample, empty_fov], include_fov=True)
    assert result["full_image"] == _evaluate([sample, empty_fov])["full_image"]
    assert result["full_image"]["pooled"]["fn"] == 1
    diagnostic = result["fov_diagnostic"]
    assert diagnostic["pooled"]["fn"] == 0
    assert diagnostic["pooled"]["tp"] == 1
    assert diagnostic["image_count"] == 1 and diagnostic["skipped_image_ids"] == ["dark"]


def test_input_validation_and_raw_annotation_decoding():
    assert decode_annotation(np.array([[0, 255, 2]], dtype=np.uint8)).tolist() == [[False, True, True]]
    for bad_probability in (math.inf, math.nan, -0.001, 1.001, 0.1j):
        with pytest.raises(ValueError, match="probability"):
            _evaluate([_sample([[bad_probability]], [[0]])])
    with pytest.raises(ValueError, match="binary"):
        _evaluate([_sample([[0.5]], [[255]])])
    with pytest.raises(ValueError, match="original image dimensions"):
        _evaluate([EvaluationSample("patch", np.ones((256, 256)), np.ones((256, 256)), (768, 768))])
    with pytest.raises(ValueError, match="original image dimensions"):
        _evaluate([_sample([[1, 1]], [[1]])])
    with pytest.raises(ValueError, match="crop_box"):
        _evaluate([_sample([[1]], [[1]], crop_box=(-1, 0, 1, 1))])
    with pytest.raises(ValueError, match="unique"):
        _evaluate([_sample([[1]], [[1]])] * 2)
    with pytest.raises(ValueError, match="At least one"):
        _evaluate([])


def test_reports_serialize_undefined_values_and_keep_protocols_separate(tmp_path):
    result = _evaluate(
        [_sample([[0]], [[0]])], checkpoint_sha256="a" * 64, thresholds=[0.5],
    )
    output = write_evaluation_report(result, tmp_path / "new-report")
    assert {path.name for path in output.iterdir()} == {
        "aggregate_metrics.json", "per_image_metrics.csv", "threshold_analysis.csv",
        "lesion_metrics.csv", "evaluation_config.yaml",
    }
    with (output / "aggregate_metrics.json").open(encoding="utf-8") as handle:
        aggregate = json.load(handle, parse_constant=lambda value: pytest.fail(f"Invalid JSON: {value}"))
    assert aggregate["full_image"]["pooled"]["dice"] is None
    assert aggregate["full_image"]["macro"]["dice"]["excluded_images"] == 1
    config = yaml.safe_load((output / "evaluation_config.yaml").read_text(encoding="utf-8"))
    assert config["coordinate_system"] == "original_resolution"
    assert config["checkpoint_sha256"] == "a" * 64
    with (output / "per_image_metrics.csv").open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle))[0]["dice"] == "NaN"
    with (output / "lesion_metrics.csv").open(newline="", encoding="utf-8") as handle:
        assert {row["protocol"] for row in csv.DictReader(handle)} == {"any_overlap", "one_to_one"}
    with pytest.raises(FileExistsError):
        write_evaluation_report(result, output)
