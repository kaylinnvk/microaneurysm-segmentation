"""Generate refinement-benefit labels for candidate patches.

Labels use only per-region lesion counts.  They do not count pixels or
ground-truth masks outside the exact candidate region.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from src.evaluation.metrics import _components, _maximum_matches


@dataclass(frozen=True)
class PatchBenefit:
    """Lesion-level refinement benefit for one candidate patch."""

    coordinate: tuple[int, int]
    tp_coarse: int
    fp_coarse: int
    tp_refined: int
    fp_refined: int
    benefit: float


def _validate_patch_map(
    probabilities: torch.Tensor,
    name: str,
) -> torch.Tensor:
    probabilities = torch.as_tensor(probabilities).detach().cpu()
    if probabilities.ndim == 3 and probabilities.shape[0] == 1:
        probabilities = probabilities[0]
    if probabilities.ndim != 2:
        raise ValueError(f"{name} must have shape [H,W] or [1,H,W]")
    if not torch.isfinite(probabilities).all().item():
        raise ValueError(f"{name} must contain only finite values")
    if torch.any((probabilities < 0) | (probabilities > 1)).item():
        raise ValueError(f"{name} must contain probabilities in [0,1]")
    return probabilities


def lesion_counts(
    probabilities: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[int, int]:
    """Return (true-positive lesions, false-positive lesions).

    Lesions are 8-connected components. Predicted components match annotated
    components using any-pixel overlap and maximum-cardinality one-to-one
    matching, matching the repository's existing lesion metrics.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    probabilities = _validate_patch_map(probabilities, "probabilities")
    target = torch.as_tensor(target).detach().cpu()
    if target.ndim == 3 and target.shape[0] == 1:
        target = target[0]
    if target.ndim != 2 or target.shape != probabilities.shape:
        raise ValueError("probabilities and target must have matching [H,W] shapes")

    target_binary = target > 0
    target_labels, target_count = _components(target_binary.numpy())
    return _lesion_counts_against_components(
        probabilities,
        target_labels,
        target_count,
        threshold,
    )


def _lesion_counts_against_components(
    probabilities: torch.Tensor,
    target_labels: np.ndarray,
    target_count: int,
    threshold: float,
) -> tuple[int, int]:
    predicted = probabilities >= threshold
    predicted_labels, predicted_count = _components(predicted.numpy())
    matched = _maximum_matches(
        predicted_labels,
        predicted_count,
        target_labels,
        target_count,
    )
    false_positives = predicted_count - matched
    return matched, false_positives


def calculate_patch_benefit(
    coordinate: tuple[int, int],
    coarse_probabilities: torch.Tensor,
    refined_probabilities: torch.Tensor,
    target: torch.Tensor,
    lambda_fp: float = 1.0,
    threshold: float = 0.5,
) -> PatchBenefit:
    """Calculate

    ``benefit = (TP_refined - TP_coarse)
                - lambda_fp * (FP_refined - FP_coarse)``.

    Inputs must already be exactly the same patch region.  Candidate
    coordinates are recorded only for traceability.
    """
    if not isinstance(lambda_fp, (int, float)):
        raise TypeError("lambda_fp must be a real number")
    if lambda_fp < 0 or not torch.isfinite(torch.tensor(float(lambda_fp))).item():
        raise ValueError("lambda_fp must be finite and nonnegative")
    x, y = coordinate
    if not isinstance(x, int) or not isinstance(y, int):
        raise TypeError("coordinate must be an integer (x,y) pair")

    coarse = _validate_patch_map(coarse_probabilities, "coarse probabilities")
    refined = _validate_patch_map(
        refined_probabilities,
        "refined probabilities",
    )
    target_tensor = torch.as_tensor(target).detach().cpu()
    if target_tensor.ndim == 3 and target_tensor.shape[0] == 1:
        target_tensor = target_tensor[0]

    if coarse.shape != refined.shape or coarse.shape != target_tensor.shape:
        raise ValueError("Coarse, refined, and target regions must have equal shapes")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    target_labels, target_count = _components(
        (target_tensor > 0).numpy()
    )
    tp_coarse, fp_coarse = _lesion_counts_against_components(
        coarse,
        target_labels,
        target_count,
        threshold,
    )
    tp_refined, fp_refined = _lesion_counts_against_components(
        refined,
        target_labels,
        target_count,
        threshold,
    )
    benefit = (
        (tp_refined - tp_coarse)
        - lambda_fp * (fp_refined - fp_coarse)
    )

    return PatchBenefit(
        coordinate=(x, y),
        tp_coarse=tp_coarse,
        fp_coarse=fp_coarse,
        tp_refined=tp_refined,
        fp_refined=fp_refined,
        benefit=float(benefit),
    )


def calculate_patch_benefits_for_patches(
    coarse_probabilities: torch.Tensor,
    refined_probabilities: torch.Tensor,
    target: torch.Tensor,
    coordinates: list[tuple[int, int]],
    patch_size: int,
    lambda_fp: float = 1.0,
    threshold: float = 0.5,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[PatchBenefit]:
    """Calculate patch benefits while validating and transferring each map once.

    ``refined_probabilities`` must have shape [N,1,P,P], aligned with
    ``coordinates``. Each patch's connected components are still evaluated
    independently, as required by the patch-level benefit definition.
    """
    coarse = _validate_patch_map(coarse_probabilities, "coarse probabilities")
    refined = torch.as_tensor(refined_probabilities).detach().cpu()
    target_tensor = torch.as_tensor(target).detach().cpu()
    if target_tensor.ndim == 3 and target_tensor.shape[0] == 1:
        target_tensor = target_tensor[0]
    if target_tensor.ndim != 2 or coarse.shape != target_tensor.shape:
        raise ValueError("Coarse probabilities and target must have matching [H,W] shapes")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if refined.ndim != 4 or refined.shape[1] != 1:
        raise ValueError("refined_probabilities must have shape [N,1,P,P]")
    if refined.shape[0] != len(coordinates) or refined.shape[2:] != (
        patch_size,
        patch_size,
    ):
        raise ValueError(
            "Refined patch predictions must match coordinates and patch_size"
        )
    if not torch.isfinite(refined).all().item():
        raise ValueError("refined probabilities must contain only finite values")
    if torch.any((refined < 0) | (refined > 1)).item():
        raise ValueError("refined probabilities must be in [0,1]")
    if not isinstance(lambda_fp, (int, float)):
        raise TypeError("lambda_fp must be a real number")
    if lambda_fp < 0 or not torch.isfinite(torch.tensor(float(lambda_fp))).item():
        raise ValueError("lambda_fp must be finite and nonnegative")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("coordinates must be unique")

    height, width = coarse.shape
    for x, y in coordinates:
        if (
            not isinstance(x, int)
            or not isinstance(y, int)
            or x < 0
            or y < 0
            or x + patch_size > width
            or y + patch_size > height
        ):
            raise ValueError("Candidate patch is outside the image")

    coarse_array = coarse.numpy()
    refined_array = refined[:, 0].numpy()
    target_array = (target_tensor.numpy() > 0)
    benefits = []
    report_every = max(1, (len(coordinates) + 3) // 4)
    for index, (x, y) in enumerate(coordinates):
        region = (
            slice(y, y + patch_size),
            slice(x, x + patch_size),
        )
        target_labels, target_count = _components(target_array[region])
        tp_coarse, fp_coarse = _lesion_counts_from_array(
            coarse_array[region],
            target_labels,
            target_count,
            threshold,
        )
        tp_refined, fp_refined = _lesion_counts_from_array(
            refined_array[index],
            target_labels,
            target_count,
            threshold,
        )
        benefit = (
            (tp_refined - tp_coarse)
            - lambda_fp * (fp_refined - fp_coarse)
        )
        benefits.append(
            PatchBenefit(
                coordinate=(x, y),
                tp_coarse=tp_coarse,
                fp_coarse=fp_coarse,
                tp_refined=tp_refined,
                fp_refined=fp_refined,
                benefit=float(benefit),
            )
        )
        processed = index + 1
        if progress_callback is not None and (
            processed % report_every == 0 or processed == len(coordinates)
        ):
            progress_callback(processed, len(coordinates))
    return benefits


def _lesion_counts_from_array(
    probabilities: np.ndarray,
    target_labels: np.ndarray,
    target_count: int,
    threshold: float,
) -> tuple[int, int]:
    predicted_labels, predicted_count = _components(probabilities >= threshold)
    matched = _maximum_matches(
        predicted_labels,
        predicted_count,
        target_labels,
        target_count,
    )
    return matched, predicted_count - matched


def calculate_patch_benefit_grid(
    coarse_probabilities: torch.Tensor,
    refined_probabilities: torch.Tensor,
    target: torch.Tensor,
    coordinates: list[tuple[int, int]],
    patch_size: int,
    lambda_fp: float = 1.0,
    threshold: float = 0.5,
) -> list[PatchBenefit]:
    """Calculate benefits for an equal-coordinate grid.

    Each region is sliced with ``target[y:y+P, x:x+P]``.  Overlapping patches
    receive separate labels but do not merge lesion counts globally.
    """
    coarse = _validate_patch_map(coarse_probabilities, "coarse probabilities")
    refined = _validate_patch_map(
        refined_probabilities,
        "refined probabilities",
    )

    target_tensor = torch.as_tensor(target).detach().cpu()
    if target_tensor.ndim == 3 and target_tensor.shape[0] == 1:
        target_tensor = target_tensor[0]
    if target_tensor.ndim != 2:
        raise ValueError("target must have shape [H,W] or [1,H,W]")
    if coarse.shape != refined.shape or coarse.shape != target_tensor.shape:
        raise ValueError("Coarse, refined, and target maps must have equal shapes")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if not isinstance(lambda_fp, (int, float)):
        raise TypeError("lambda_fp must be a real number")
    if lambda_fp < 0 or not torch.isfinite(torch.tensor(float(lambda_fp))).item():
        raise ValueError("lambda_fp must be finite and nonnegative")
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("coordinates must be unique")

    height, width = coarse.shape
    benefits = []

    for x, y in coordinates:
        if (
            not isinstance(x, int)
            or not isinstance(y, int)
            or x < 0
            or y < 0
            or x + patch_size > width
            or y + patch_size > height
        ):
            raise ValueError("Candidate patch is outside the image")

        region = (
            slice(y, y + patch_size),
            slice(x, x + patch_size),
        )
        benefits.append(calculate_patch_benefit(
            coordinate=(x, y),
            coarse_probabilities=coarse[region],
            refined_probabilities=refined[region],
            target=target_tensor[region],
            lambda_fp=lambda_fp,
            threshold=threshold,
        ))

    return benefits
