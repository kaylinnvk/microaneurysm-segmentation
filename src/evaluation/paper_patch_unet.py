"""Common original-resolution evaluation for both patch U-Net models."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from src.evaluation.metrics import _components, _maximum_cardinality_matching
from src.evaluation.valid_region_metrics import _binary_map, _single_map, estimate_retinal_fov


PIXEL_COUNTS = ("tp", "fp", "tn", "fn")
PIXEL_METRICS = ("dice", "iou", "precision", "recall", "accuracy")
LESION_PROTOCOLS = ("any_overlap", "one_to_one")


@dataclass(frozen=True)
class EvaluationSample:
    image_id: str
    probability: torch.Tensor | np.ndarray
    target: torch.Tensor | np.ndarray
    original_size: tuple[int, int]
    crop_box: tuple[int, int, int, int] | None = None
    original_rgb: torch.Tensor | np.ndarray | None = None


def decode_annotation(raw: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Decode an original single-channel dataset annotation by raw value > 0."""
    annotation = _single_map(raw, "annotation")
    if annotation.is_complex() or not torch.isfinite(annotation).all():
        raise ValueError("annotation must contain finite real values")
    return annotation > 0


def _ratio(numerator, denominator) -> float:
    return numerator / denominator if denominator else math.nan


def _threshold(value: float) -> float:
    if not 0 <= value <= 1:
        raise ValueError("threshold must be finite and in [0,1]")
    return float(value)


def _validated_maps(sample: EvaluationSample) -> tuple[torch.Tensor, np.ndarray]:
    probability = _single_map(sample.probability, "probability")
    target = _binary_map(sample.target, "target")
    if probability.shape != target.shape or probability.shape != tuple(sample.original_size):
        raise ValueError("probability and target must match the original image dimensions")
    if probability.is_complex() or not torch.isfinite(probability).all():
        raise ValueError("probability must contain finite real values")
    if not ((0 <= probability) & (probability <= 1)).all():
        raise ValueError("probability values must be in [0,1]")
    return probability, target.numpy()


def _pixel_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn),
    }


def _lesion_metrics(
    ground_truth_lesions: int, predicted_components: int, detected_ground_truth_lesions: int,
    unmatched_predicted_components: int, image_count: int, *, one_to_one: bool,
) -> dict:
    metrics = {
        "ground_truth_lesions": ground_truth_lesions,
        "predicted_components": predicted_components,
        "detected_ground_truth_lesions": detected_ground_truth_lesions,
        "unmatched_ground_truth_lesions": ground_truth_lesions - detected_ground_truth_lesions,
        "unmatched_predicted_components": unmatched_predicted_components,
        "lesion_sensitivity": _ratio(detected_ground_truth_lesions, ground_truth_lesions),
        "false_positives_per_image": _ratio(unmatched_predicted_components, image_count),
    }
    if one_to_one:
        metrics["matched_lesions"] = detected_ground_truth_lesions
    return metrics


def _evaluate_masks(
    pred: np.ndarray, truth: np.ndarray, truth_components: tuple[np.ndarray, int],
    pixel_count: int,
) -> dict:
    truth_labels, truth_count = truth_components
    pred_labels, pred_count = _components(pred)
    shared = pred & truth
    tp = int(shared.sum())
    fp = int(pred.sum()) - tp
    fn = int(truth.sum()) - tp
    any_truth = any_preds = matched = 0
    if tp:
        stride = truth_count + 1
        keys = np.unique(pred_labels[shared].astype(np.int64) * stride + truth_labels[shared])
        pred_ids, truth_ids = np.divmod(keys, stride)
        adjacency = [[] for _ in range(pred_count)]
        for pred_id, truth_id in zip(pred_ids, truth_ids, strict=True):
            adjacency[pred_id - 1].append(int(truth_id - 1))
        any_preds = len(np.unique(pred_ids))
        any_truth = len(np.unique(truth_ids))
        matched = _maximum_cardinality_matching(adjacency, truth_count)
    return {
        "pixel": _pixel_metrics(tp, fp, pixel_count - tp - fp - fn, fn),
        "lesions": {
            "any_overlap": _lesion_metrics(
                truth_count, pred_count, any_truth, pred_count - any_preds, 1, one_to_one=False,
            ),
            "one_to_one": _lesion_metrics(
                truth_count, pred_count, matched, pred_count - matched, 1, one_to_one=True,
            ),
        },
    }


def _crop_support(truth: np.ndarray, crop_box: tuple[int, int, int, int] | None) -> dict:
    height, width = truth.shape
    box = (0, 0, width, height) if crop_box is None else crop_box
    if len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in box):
        raise ValueError("crop_box must contain four integer coordinates")
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("crop_box must lie within the original image dimensions")
    total = int(truth.sum())
    return _support_totals(
        truth.size, (x1 - x0) * (y1 - y0), total, total - int(truth[y0:y1, x0:x1].sum()),
    )


SUPPORT_COUNTS = ("image_pixels", "support_pixels", "gt_positive_pixels", "gt_positive_outside_support")


def _support_totals(image_pixels: int, support_pixels: int, gt_positive_pixels: int,
                    gt_positive_outside_support: int) -> dict:
    return {
        "image_pixels": image_pixels,
        "support_pixels": support_pixels,
        "support_fraction": _ratio(support_pixels, image_pixels),
        "gt_positive_pixels": gt_positive_pixels,
        "gt_positive_outside_support": gt_positive_outside_support,
        "gt_positive_outside_support_percentage": 100 * _ratio(
            gt_positive_outside_support, gt_positive_pixels,
        ),
    }


def _summarize(records: list[dict]) -> dict:
    macro = {}
    for name in PIXEL_METRICS:
        values = [row["pixel"][name] for row in records if not math.isnan(row["pixel"][name])]
        macro[name] = {
            "mean": float(np.mean(values)) if values else math.nan,
            "median": float(np.median(values)) if values else math.nan,
            "std": float(np.std(values)) if values else math.nan,
            "contributing_images": len(values),
            "excluded_images": len(records) - len(values),
        }
    lesions = {}
    for protocol in LESION_PROTOCOLS:
        counts = [row["lesions"][protocol] for row in records]
        lesions[protocol] = _lesion_metrics(
            sum(row["ground_truth_lesions"] for row in counts),
            sum(row["predicted_components"] for row in counts),
            sum(row["detected_ground_truth_lesions"] for row in counts),
            sum(row["unmatched_predicted_components"] for row in counts),
            len(records), one_to_one=protocol == "one_to_one",
        )
    return {
        "image_count": len(records),
        "pooled": _pixel_metrics(*(sum(row["pixel"][name] for row in records) for name in PIXEL_COUNTS)),
        "macro": macro,
        "lesions": lesions,
    }


def evaluate_predictions(
    samples: Iterable[EvaluationSample],
    *,
    dataset: str,
    split: str,
    checkpoint_id: str,
    checkpoint_sha256: str | None = None,
    threshold: float = 0.5,
    thresholds: Sequence[float] = (),
    include_fov: bool = False,
) -> dict:
    """Evaluate restored probabilities. No inference, threshold selection or data loading.

    Threshold sweeps are opt-in and restricted to DDR validation. An optional
    FOV diagnostic uses original RGB and leaves primary scores untouched.
    """
    primary = _threshold(threshold)
    sweep = tuple(dict.fromkeys(_threshold(value) for value in thresholds))
    if not all(isinstance(label, str) and label.strip() for label in (dataset, split, checkpoint_id)):
        raise ValueError("dataset, split, and checkpoint_id must be nonempty strings")
    if sweep and (dataset.lower() != "ddr" or split.lower() not in {"valid", "validation"}):
        raise ValueError("Threshold sensitivity is restricted to DDR validation")
    assessments = {value: [] for value in (primary, *sweep)}
    seen_ids = set()
    fov_records = []
    fov_skipped = []
    for sample in samples:
        if not sample.image_id or sample.image_id in seen_ids:
            raise ValueError("Each original image must have a unique nonempty image_id")
        seen_ids.add(sample.image_id)
        probability, truth = _validated_maps(sample)
        support = _crop_support(truth, sample.crop_box)
        truth_components = _components(truth)
        for value, records in assessments.items():
            prediction = (probability >= value).numpy()
            record = _evaluate_masks(prediction, truth, truth_components, truth.size)
            records.append({"image_id": sample.image_id, **record})
            if value == primary:
                record = records[-1]
                record["original_size"] = list(truth.shape)
                record["crop_support"] = support
                if include_fov:
                    if sample.original_rgb is None:
                        raise ValueError("FOV diagnostic requires original_rgb for every image")
                    region = estimate_retinal_fov(sample.original_rgb).numpy()
                    if region.shape != truth.shape:
                        raise ValueError("original_rgb must match original image dimensions")
                    pixels = int(region.sum())
                    if pixels:
                        in_region = truth & region
                        scores = _evaluate_masks(prediction & region, in_region, _components(in_region), pixels)
                        fov_records.append({"image_id": sample.image_id, **scores})
                    else:
                        fov_skipped.append(sample.image_id)
    if not seen_ids:
        raise ValueError("At least one original image is required")
    per_image = assessments[primary]
    result = {
        "config": {
            "checkpoint_id": checkpoint_id, "checkpoint_sha256": checkpoint_sha256,
            "dataset": dataset, "split": split, "image_count": len(per_image),
            "threshold": primary, "threshold_comparator": ">=", "threshold_analysis": list(sweep),
            "aggregation": ["pooled_confusion_counts", "per_image_macro_population_std"],
            "lesion_matching": list(LESION_PROTOCOLS), "connectivity": 8,
            "coordinate_system": "original_resolution", "primary_region": "full_image",
            "crop_support_diagnostic": True, "fov_diagnostic": include_fov,
        },
        "full_image": _summarize(per_image),
        "per_image": per_image,
        "crop_support": _support_totals(
            *(sum(row["crop_support"][key] for row in per_image) for key in SUPPORT_COUNTS)
        ),
        "threshold_analysis": [],
    }
    for value in sweep:
        summary = result["full_image"] if value == primary else _summarize(assessments[value])
        result["threshold_analysis"].append({
            "threshold": value,
            **{key: summary["pooled"][key] for key in PIXEL_METRICS},
            **{
                f"{protocol}_{metric}": summary["lesions"][protocol][metric]
                for protocol in LESION_PROTOCOLS
                for metric in ("lesion_sensitivity", "false_positives_per_image")
            },
        })
    if include_fov:
        result["fov_diagnostic"] = {
            "region": "estimated_original_rgb_fov",
            "heuristic": "uint8_max_rgb > 13",
            "threshold": primary,
            **_summarize(fov_records),
            "per_image": fov_records,
            "skipped_image_ids": fov_skipped,
        }
    return result
