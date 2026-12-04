"""Cached-prediction diagnostics for the frozen two-stage baseline."""

from .cached_analysis import (
    PredictionCache,
    candidate_coverage,
    fuse_probabilities,
    lesion_complementarity,
    oracle_select,
    oracle_select_dice_gain,
    precision_recall_curve,
    threshold_sweep,
    weighted_reconstruct,
)

__all__ = [
    "PredictionCache",
    "candidate_coverage",
    "fuse_probabilities",
    "lesion_complementarity",
    "oracle_select",
    "oracle_select_dice_gain",
    "precision_recall_curve",
    "threshold_sweep",
    "weighted_reconstruct",
]
