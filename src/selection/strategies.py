"""Patch selection strategies for high-resolution refinement."""

import random
from collections.abc import Sequence

import torch

from src.data_processing.patches import extract_patch
from src.selection.features import (
    FEATURE_NAMES,
    binary_entropy,
    extract_patch_features,
    feature_matrix,
)
from src.selection.expanded_features import SCHEMAS, extract_expanded_patch_features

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
    transform=None,
) -> list[Coordinate]:
    _validate(probabilities, coordinates, patch_size, budget)

    if budget == 0 or not coordinates:
        return []

    score_map = probabilities if transform is None else transform(probabilities)
    scores = torch.stack(
        [score_fn(extract_patch(score_map, coord, patch_size)) for coord in coordinates]
    ).tolist()

    # Stable ordering ensures reproducible tie-breaking.
    ranked_indices = sorted(
        range(len(coordinates)),
        key=lambda i: scores[i],
        reverse=True,
    )
    return [coordinates[i] for i in ranked_indices[:budget]]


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

    return _select_by_score(
        probabilities,
        coordinates,
        patch_size,
        budget,
        score_fn=torch.mean,
        transform=binary_entropy,
    )


class LearnedBenefitSelector:
    """Callable top-K selector backed by the benefit MLP."""

    def __init__(
        self,
        model,
        scaler,
        feature_names=FEATURE_NAMES,
        threshold: float = 0.5,
        percentile: float = 90.0,
    ):
        self.model = model
        self.scaler = scaler
        self.feature_names = tuple(feature_names)
        self.threshold = threshold
        self.percentile = percentile

        schema = next((name for name, names in SCHEMAS.items() if tuple(names) == self.feature_names), None)
        if schema is None:
            raise ValueError("Unsupported or mismatched selector feature schema")
        if model.config["input_size"] != len(self.feature_names):
            raise ValueError("Selector model input dimension does not match feature schema")
        if scaler.mean is None or scaler.mean.numel() != len(self.feature_names):
            raise ValueError("Selector scaler dimension does not match feature schema")
        self.feature_schema = schema
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be between 0 and 100")

    @torch.no_grad()
    def __call__(
        self,
        probabilities: torch.Tensor,
        coordinates: Sequence[Coordinate],
        patch_size: int,
        budget: int,
    ) -> list[Coordinate]:
        _validate(probabilities, coordinates, patch_size, budget)

        if budget == 0:
            return []

        if self.feature_schema == "original":
            records = extract_patch_features(
                probabilities=probabilities, coordinates=coordinates,
                patch_size=patch_size, threshold=self.threshold,
                percentile=self.percentile,
            )
            features = feature_matrix(records)
        else:
            # Expanded schemas have fixed, checkpoint-recorded thresholds.
            if self.threshold != .5 or self.percentile != 90.0:
                raise ValueError("Expanded selector schemas require threshold=0.5 and percentile=90")
            features = extract_expanded_patch_features(
                probabilities, coordinates, patch_size, self.feature_schema
            )
        # Checkpoints commonly keep the scaler and MLP on CPU, even when
        # the segmentation models and feature extraction run on CUDA.
        if self.scaler.mean is not None:
            features = features.to(self.scaler.mean.device)
        standardized = self.scaler.transform(features)
        self.model.eval()
        model_device = next(self.model.parameters()).device
        scores = self.model(standardized.to(model_device)).detach().cpu()

        ranked = sorted(
            range(len(coordinates)),
            key=lambda i: (-float(scores[i].item()), i),
        )
        return [coordinates[i] for i in ranked[: min(budget, len(coordinates))]]


class RankNormalizedHybridSelector(LearnedBenefitSelector):
    """Fixed-weight learned-benefit/uncertainty selector for frozen evaluation.

    Endpoint weights deliberately call the production endpoint rankers, rather
    than percentile-normalizing them, so w=0 and w=1 are exact reproductions.
    """
    def __init__(self, *args, mlp_weight: float = .75, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= mlp_weight <= 1: raise ValueError("mlp_weight must be in [0,1]")
        self.mlp_weight = mlp_weight

    @staticmethod
    def _percentile(values: torch.Tensor) -> torch.Tensor:
        n=len(values)
        if n<=1:return torch.ones_like(values)
        order=torch.argsort(values,stable=True);ranks=torch.empty(n,dtype=values.dtype,device=values.device);start=0
        while start<n:
            end=start+1
            while end<n and values[order[end]]==values[order[start]]:end+=1
            ranks[order[start:end]]=(start+end-1)/2;start=end
        return ranks/(n-1)

    @torch.no_grad()
    def __call__(self, probabilities, coordinates, patch_size, budget):
        _validate(probabilities,coordinates,patch_size,budget)
        if budget==0:return []
        if self.mlp_weight==0:return select_uncertainty(probabilities,coordinates,patch_size,budget)
        if self.mlp_weight==1:return super().__call__(probabilities,coordinates,patch_size,budget)
        if self.feature_schema=='original':
            features=feature_matrix(extract_patch_features(probabilities,coordinates,patch_size,self.threshold,self.percentile))
        else:features=extract_expanded_patch_features(probabilities,coordinates,patch_size,self.feature_schema)
        if self.scaler.mean is not None:features=features.to(self.scaler.mean.device)
        scores=self.model(self.scaler.transform(features).to(next(self.model.parameters()).device)).detach().cpu()
        entropy=binary_entropy(probabilities)
        uncertainty=torch.stack([extract_patch(entropy,c,patch_size).mean() for c in coordinates]).cpu()
        combined=self.mlp_weight*self._percentile(scores)+(1-self.mlp_weight)*self._percentile(uncertainty)
        ranked=sorted(range(len(coordinates)),key=lambda i:(-float(combined[i]),i))
        return [coordinates[i] for i in ranked[:min(budget,len(coordinates))]]
