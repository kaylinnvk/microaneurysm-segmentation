"""Pixel and lesion metrics for binary microaneurysm segmentation."""

from collections.abc import Sequence

import cv2
import numpy as np
import torch


def _components(mask: np.ndarray) -> list[np.ndarray]:
    count, labels, _, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return [labels == label for label in range(1, count)]


def _maximum_matches(predicted: list[np.ndarray], truth: list[np.ndarray]) -> int:
    """Maximum-cardinality bipartite match where lesion masks overlap."""
    edges = [[j for j, gt in enumerate(truth) if np.any(pred & gt)]
             for pred in predicted]
    assigned = [-1] * len(truth)

    def augment(pred_index: int, visited: set[int]) -> bool:
        for gt_index in edges[pred_index]:
            if gt_index in visited:
                continue
            visited.add(gt_index)
            if assigned[gt_index] < 0 or augment(assigned[gt_index], visited):
                assigned[gt_index] = pred_index
                return True
        return False

    return sum(augment(i, set()) for i in range(len(predicted)))


def segmentation_metrics(probabilities: torch.Tensor, target: torch.Tensor,
                         threshold: float = 0.5) -> dict[str, float | int]:
    """Metrics over pooled pixels and image-wise connected-component lesions.

    Inputs are sequences [N,1,H,W] or [N,H,W], aligned and unpadded.
    Lesions use 8-connected components and overlap-based one-to-one matching.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    probs = torch.as_tensor(probabilities).detach().cpu()
    labels = torch.as_tensor(target).detach().cpu().bool()
    if probs.ndim == 4 and probs.shape[1] == 1:
        probs = probs[:, 0]
    if labels.ndim == 4 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if probs.shape != labels.shape or probs.ndim != 3:
        raise ValueError("Inputs must have matching shape [N,H,W] or [N,1,H,W]")
    pred = probs >= threshold
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    precision = tp / (tp + fp) if tp + fp else 1.0
    sensitivity = tp / (tp + fn) if tp + fn else 1.0
    matched = lesion_count = false_positives = empty_fp = 0
    for p, gt in zip(pred.numpy(), labels.numpy()):
        p_components, gt_components = _components(p), _components(gt)
        n_matched = _maximum_matches(p_components, gt_components)
        matched += n_matched
        lesion_count += len(gt_components)
        false_positives += len(p_components) - n_matched
        if not gt_components:
            empty_fp += len(p_components)
    return {
        "dice": dice, "iou": iou, "precision": precision,
        "sensitivity": sensitivity,
        "lesion_sensitivity": matched / lesion_count if lesion_count else 1.0,
        "false_positives_per_image": false_positives / len(labels) if len(labels) else 0.0,
        "empty_image_false_positives": empty_fp,
        "empty_images": sum(not np.any(mask) for mask in labels.numpy()),
    }


def segmentation_metrics_variable(
    probabilities: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute the same pooled/image-level metrics for differently sized images."""
    if len(probabilities) != len(targets):
        raise ValueError("probabilities and targets must have equal lengths")
    accumulator = SegmentationMetricsAccumulator(threshold)
    for probability, target in zip(probabilities, targets):
        accumulator.update(probability, target)
    return accumulator.compute()


class SegmentationMetricsAccumulator:
    """Incrementally pool pixel and image-wise lesion statistics."""

    def __init__(self, threshold: float = 0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        self.threshold = threshold
        self.tp = self.fp = self.fn = 0
        self.matched = self.lesions = 0
        self.false_positives = self.empty_image_false_positives = 0
        self.empty_images = self.image_count = 0

    def update(self, probability: torch.Tensor, target: torch.Tensor) -> dict[str, float | int]:
        """Accumulate one image and return its image-level metric record."""
        probs = torch.as_tensor(probability).detach().cpu()
        labels = torch.as_tensor(target).detach().cpu().bool()
        if probs.ndim == 3 and probs.shape[0] == 1:
            probs = probs[0]
        if labels.ndim == 3 and labels.shape[0] == 1:
            labels = labels[0]
        if probs.ndim != 2 or probs.shape != labels.shape:
            raise ValueError("Each probability and target must match as [H,W] or [1,H,W]")

        pred = probs >= self.threshold
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        predicted_components = _components(pred.numpy())
        target_components = _components(labels.numpy())
        matched = _maximum_matches(predicted_components, target_components)
        false_positives = len(predicted_components) - matched
        is_empty = not target_components

        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.matched += matched
        self.lesions += len(target_components)
        self.false_positives += false_positives
        self.empty_images += int(is_empty)
        self.empty_image_false_positives += false_positives if is_empty else 0
        self.image_count += 1
        return _format_metrics(
            tp, fp, fn, matched, len(target_components), false_positives,
            false_positives if is_empty else 0, int(is_empty), 1,
        )

    def compute(self) -> dict[str, float | int]:
        return _format_metrics(
            self.tp, self.fp, self.fn, self.matched, self.lesions,
            self.false_positives, self.empty_image_false_positives,
            self.empty_images, self.image_count,
        )


def _format_metrics(tp: int, fp: int, fn: int, matched: int, lesions: int,
                    false_positives: int, empty_fp: int, empty_images: int,
                    image_count: int) -> dict[str, float | int]:
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    precision = tp / (tp + fp) if tp + fp else 1.0
    sensitivity = tp / (tp + fn) if tp + fn else 1.0
    return {
        "dice": dice, "iou": iou, "precision": precision,
        "sensitivity": sensitivity,
        "lesion_sensitivity": matched / lesions if lesions else 1.0,
        "false_positives_per_image": false_positives / image_count if image_count else 0.0,
        "empty_image_false_positives": empty_fp,
        "empty_images": empty_images,
    }
