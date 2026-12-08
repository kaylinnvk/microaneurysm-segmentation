"""Pixel and lesion metrics for binary microaneurysm segmentation."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import torch


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Return a compact component label map and the number of foreground labels."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return labels, count - 1


def _maximum_cardinality_matching(
    adjacency: list[list[int]], truth_count: int
) -> int:
    """Hopcroft-Karp matching over sparse, zero-based adjacency lists."""
    predicted_count = len(adjacency)
    unmatched = -1
    pair_pred = [unmatched] * predicted_count
    pair_truth = [unmatched] * truth_count
    infinity = predicted_count + truth_count + 1
    distance = [infinity] * predicted_count
    shortest = infinity

    def build_layers() -> bool:
        nonlocal shortest
        queue = []
        for pred_id in range(predicted_count):
            if pair_pred[pred_id] == unmatched:
                distance[pred_id] = 0
                queue.append(pred_id)
            else:
                distance[pred_id] = infinity
        shortest = infinity
        head = 0
        while head < len(queue):
            pred_id = queue[head]
            head += 1
            if distance[pred_id] >= shortest:
                continue
            for truth_id in adjacency[pred_id]:
                next_pred = pair_truth[truth_id]
                if next_pred == unmatched:
                    shortest = distance[pred_id] + 1
                elif distance[next_pred] == infinity:
                    distance[next_pred] = distance[pred_id] + 1
                    queue.append(next_pred)
        return shortest != infinity

    matching = 0
    while build_layers():
        next_edge = [0] * predicted_count
        for root in range(predicted_count):
            if pair_pred[root] != unmatched or distance[root] != 0:
                continue

            stack = [root]
            path_truth: list[int] = []
            augmented = False
            while stack:
                pred_id = stack[-1]
                advanced = False
                while next_edge[pred_id] < len(adjacency[pred_id]):
                    truth_id = adjacency[pred_id][next_edge[pred_id]]
                    next_edge[pred_id] += 1
                    next_pred = pair_truth[truth_id]
                    if next_pred == unmatched:
                        if distance[pred_id] + 1 != shortest:
                            continue
                        pair_pred[pred_id] = truth_id
                        pair_truth[truth_id] = pred_id
                        for index in range(len(path_truth) - 1, -1, -1):
                            parent_pred = stack[index]
                            parent_truth = path_truth[index]
                            pair_pred[parent_pred] = parent_truth
                            pair_truth[parent_truth] = parent_pred
                        matching += 1
                        augmented = True
                        break
                    if distance[next_pred] == distance[pred_id] + 1:
                        stack.append(next_pred)
                        path_truth.append(truth_id)
                        advanced = True
                        break
                if augmented:
                    break
                if not advanced:
                    distance[pred_id] = infinity
                    stack.pop()
                    if path_truth:
                        path_truth.pop()

    return matching


def _maximum_matches(
    predicted_labels: np.ndarray,
    predicted_count: int,
    truth_labels: np.ndarray,
    truth_count: int,
) -> int:
    """Match components connected by any shared foreground pixel."""
    if predicted_count == 0 or truth_count == 0:
        return 0
    overlap = (predicted_labels != 0) & (truth_labels != 0)
    if not np.any(overlap):
        return 0
    # Unique scalar pair keys avoid an NxM matrix and a two-column pixel array.
    truth_stride = truth_count + 1
    pair_keys = (
        predicted_labels[overlap].astype(np.int64) * truth_stride
        + truth_labels[overlap]
    )
    unique_pairs = np.unique(pair_keys)
    adjacency = [[] for _ in range(predicted_count)]
    for key in unique_pairs:
        pred_id, truth_id = divmod(int(key), truth_stride)
        adjacency[pred_id - 1].append(truth_id - 1)
    return _maximum_cardinality_matching(adjacency, truth_count)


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
        p_labels, p_count = _components(p)
        gt_labels, gt_count = _components(gt)
        n_matched = _maximum_matches(p_labels, p_count, gt_labels, gt_count)
        matched += n_matched
        lesion_count += gt_count
        false_positives += p_count - n_matched
        if gt_count == 0:
            empty_fp += p_count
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


@dataclass(frozen=True)
class SegmentationMetricTarget:
    """Prepared ground truth shared by predictions for the same image."""

    mask: np.ndarray
    component_labels: np.ndarray
    component_count: int
    pixel_count: int

    @classmethod
    def from_tensor(cls, target: torch.Tensor) -> "SegmentationMetricTarget":
        labels = torch.as_tensor(target).detach().cpu()
        if labels.ndim == 3 and labels.shape[0] == 1:
            labels = labels[0]
        if labels.ndim != 2:
            raise ValueError("Expected target [H,W] or [1,H,W]")
        mask = labels.bool().numpy()
        components, count = _components(mask)
        return cls(mask, components, count, int(np.count_nonzero(mask)))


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

    def update(
        self, probability: torch.Tensor, target: torch.Tensor | SegmentationMetricTarget
    ) -> dict[str, float | int]:
        """Accumulate one image and return its image-level metric record."""
        if not isinstance(target, SegmentationMetricTarget):
            target = SegmentationMetricTarget.from_tensor(target)
        probs = torch.as_tensor(probability).detach()
        if probs.ndim == 3 and probs.shape[0] == 1:
            probs = probs[0]
        if probs.ndim != 2 or probs.shape != target.mask.shape:
            raise ValueError("Each probability and target must match as [H,W] or [1,H,W]")

        pred = (probs >= self.threshold).cpu().numpy()
        tp = int(np.count_nonzero(pred[target.mask]))
        fp = int(np.count_nonzero(pred)) - tp
        fn = target.pixel_count - tp
        predicted_labels, predicted_count = _components(pred)
        target_count = target.component_count
        matched = _maximum_matches(
            predicted_labels, predicted_count, target.component_labels, target_count
        )
        false_positives = predicted_count - matched
        is_empty = target_count == 0

        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.matched += matched
        self.lesions += target_count
        self.false_positives += false_positives
        self.empty_images += int(is_empty)
        self.empty_image_false_positives += false_positives if is_empty else 0
        self.image_count += 1
        return _format_metrics(
            tp, fp, fn, matched, target_count, false_positives,
            false_positives if is_empty else 0, int(is_empty), 1,
        )

    def compute(self) -> dict[str, float | int]:
        return _format_metrics(
            self.tp, self.fp, self.fn, self.matched, self.lesions,
            self.false_positives, self.empty_image_false_positives,
            self.empty_images, self.image_count,
        )

    def state_dict(self) -> dict[str, int | float]:
        """Return a JSON-safe checkpoint for a streamed evaluation."""
        return {
            "threshold": self.threshold, "tp": self.tp, "fp": self.fp,
            "fn": self.fn, "matched": self.matched, "lesions": self.lesions,
            "false_positives": self.false_positives,
            "empty_image_false_positives": self.empty_image_false_positives,
            "empty_images": self.empty_images, "image_count": self.image_count,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, int | float]) -> "SegmentationMetricsAccumulator":
        """Restore a checkpoint made by :meth:`state_dict`."""
        result = cls(float(state["threshold"]))
        for name in (
            "tp", "fp", "fn", "matched", "lesions", "false_positives",
            "empty_image_false_positives", "empty_images", "image_count",
        ):
            setattr(result, name, int(state[name]))
        return result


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
