"""Evaluation helpers for original-resolution two-stage pipeline predictions."""

from __future__ import annotations

import math

import torch

from src.evaluation.metrics import SegmentationMetricsAccumulator

METRIC_KEYS = (
    "dice",
    "iou",
    "precision",
    "sensitivity",
    "lesion_sensitivity",
    "false_positives_per_image",
    "empty_image_false_positives",
    "empty_images",
)


class IntegratedMetricsAccumulator:
    """Compare coarse and refined probabilities against common ground truth.

    Metrics are delegated to :class:`SegmentationMetricsAccumulator`, preserving
    its pooled-pixel aggregation and 8-connected, maximum-cardinality lesion
    matching definitions.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.coarse = SegmentationMetricsAccumulator(threshold)
        self.refined = SegmentationMetricsAccumulator(threshold)

    def update(
        self,
        coarse_probabilities: torch.Tensor,
        refined_probabilities: torch.Tensor,
        target: torch.Tensor,
    ) -> dict:
        """Record aligned predictions for one original-resolution image."""
        coarse = torch.as_tensor(coarse_probabilities)
        refined = torch.as_tensor(refined_probabilities)
        truth = torch.as_tensor(target)
        if coarse.shape != truth.shape or refined.shape != truth.shape:
            raise ValueError(
                "Coarse probabilities, refined probabilities, and ground truth "
                "must have identical shapes; got "
                f"{tuple(coarse.shape)}, {tuple(refined.shape)}, {tuple(truth.shape)}"
            )
        return {
            "coarse": self.coarse.update(coarse, truth),
            "refined": self.refined.update(refined, truth),
        }

    def compute(self) -> dict:
        """Return aggregate metrics and explicitly signed refinement deltas."""
        coarse = self.coarse.compute()
        refined = self.refined.compute()
        delta = {
            key: refined[key] - coarse[key]
            for key in METRIC_KEYS
        }
        return {
            "coarse_only": coarse,
            "refined": refined,
            "delta_refined_minus_coarse": delta,
            "false_positives_per_image_reduction": (
                coarse["false_positives_per_image"]
                - refined["false_positives_per_image"]
            ),
        }


def finite_seconds(value: float) -> float:
    """Convert a timing measurement into JSON-safe finite seconds."""
    if not math.isfinite(value) or value < 0:
        raise ValueError("timing must be finite and non-negative")
    return float(value)
