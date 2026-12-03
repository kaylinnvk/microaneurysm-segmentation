"""Patch selection strategies for high-resolution refinement."""

import random
from collections.abc import Sequence

import torch

from src.data_processing.patches import extract_patch

Coordinate = tuple[int, int]


def _validate(
    probabilities: torch.Tensor,
    coordinates: Sequence[Coordinate],
    patch_size: int,
    budget: int,
) -> None:
    if probabilities.ndim != 3 or probabilities.shape[0] != 1:
        raise ValueError("Expected probabilities [1, H, W]")
    if not probabilities.is_floating_point():
        raise ValueError("Probabilities must be floating-point")
    if not torch.isfinite(probabilities).all().item():
        raise ValueError("Probabilities must be finite")
    if not ((probabilities >= 0) & (probabilities <= 1)).all().item():
        raise ValueError("Probabilities must be between 0 and 1")
    if patch_size <= 0 or budget < 0:
        raise ValueError("Invalid patch size or budget")
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("Duplicate candidate coordinates")

    # Also check that every candidate fits inside the image.
    for coordinate in coordinates:
        extract_patch(probabilities, coordinate, patch_size)


def select_random(
    probabilities: torch.Tensor,
    coordinates: Sequence[Coordinate],
    patch_size: int,
    budget: int,
    seed: int = 42,
) -> list[Coordinate]:
    """Random baseline, independent of model predictions."""
    _validate(probabilities, coordinates, patch_size, budget)

    rng = random.Random(seed)
    ranked = list(coordinates)
    rng.shuffle(ranked)
    # A prefix of a single deterministic permutation makes larger budgets
    # extend smaller ones for the same image-specific seed.
    return ranked[:min(budget, len(ranked))]


def _select_by_score(
    probabilities: torch.Tensor,
    coordinates: Sequence[Coordinate],
    patch_size: int,
    budget: int,
    score_fn,
) -> list[Coordinate]:
    _validate(probabilities, coordinates, patch_size, budget)

    if budget == 0:
        return []

    scores = []
    for coord in coordinates:
        patch = extract_patch(probabilities, coord, patch_size)
        scores.append(score_fn(patch).item())

    # Stable ordering ensures reproducible tie-breaking.
    ranked_indices = sorted(
        range(len(coordinates)),
        key=lambda i: scores[i],
        reverse=True,
    )
    return [
        coordinates[i]
        for i in ranked_indices[:budget]
    ]


def select_probability(
    probabilities: torch.Tensor,
    coordinates: Sequence[Coordinate],
    patch_size: int,
    budget: int,
) -> list[Coordinate]:
    """Rank patches by their maximum predicted MA probability."""
    return _select_by_score(
        probabilities,
        coordinates,
        patch_size,
        budget,
        score_fn=lambda p: p.max(),
    )


def select_uncertainty(
    probabilities: torch.Tensor,
    coordinates: Sequence[Coordinate],
    patch_size: int,
    budget: int,
) -> list[Coordinate]:
    """Rank patches by mean binary predictive entropy.

    High entropy corresponds to predictions near 0.5.
    This measures uncertainty in the coarse predictions,
    not the expected benefit of high-resolution refinement.
    """
    def entropy_score(p):
        # Avoid log(0) without changing the caller's tensor.
        eps = torch.finfo(p.dtype).eps
        q = p.clamp(eps, 1 - eps)
        entropy = -(q * torch.log(q)
                    + (1 - q) * torch.log1p(-q))
        return entropy.mean()

    return _select_by_score(
        probabilities,
        coordinates,
        patch_size,
        budget,
        score_fn=entropy_score,
    )
