"""Two-stage microaneurysm segmentation inference pipeline."""

import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.patches import (
    extract_patch,
    generate_patch_coordinates,
)
from src.evaluation.merging import merge_patch_predictions


def select_top_probability(
    coarse_probs: torch.Tensor,
    coordinates: list[tuple[int, int]],
    patch_size: int,
    budget: int,
) -> list[tuple[int, int]]:
    """Temporary selection baseline: rank patches by max probability."""
    if budget < 0:
        raise ValueError("budget must be nonnegative")

    scores = [
        extract_patch(coarse_probs, coord, patch_size).max().item()
        for coord in coordinates
    ]

    ranked = sorted(
        zip(coordinates, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return [coord for coord, _ in ranked[:budget]]


@torch.no_grad()
def run_pipeline(
    coarse_model: torch.nn.Module,
    patch_model: torch.nn.Module,
    coarse_sample: dict,
    original_sample: dict,
    budget: int = 50,
    patch_size: int = 256,
    stride: int = 128,
    patch_batch_size: int = 8,
) -> dict:
    """Run coarse prediction, patch selection, refinement and merging.

    Expects single-image, unbatched samples from RetinalDataset.
    Both models must be on the same device.
    """
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    if stride <= 0 or stride > patch_size:
        raise ValueError("stride must be between 1 and patch_size")

    if patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be positive")

    if coarse_sample["image_id"] != original_sample["image_id"]:
        raise ValueError("Coarse and original samples must match")

    device = next(coarse_model.parameters()).device

    original_image = original_sample["image"]
    coarse_image = coarse_sample["image"].unsqueeze(0).to(device)

    # 1. Run coarse U-Net.
    coarse_logits = coarse_model(coarse_image)
    coarse_probs = torch.sigmoid(coarse_logits)

    if coarse_probs.shape != (
        1, 1, *coarse_sample["image"].shape[-2:]
    ):
        raise ValueError("Unexpected coarse model output shape")

    # 2. Restore coarse probabilities to original resolution.
    original_coarse_probs = restore_probability_map(
        coarse_probs[0],
        coarse_sample["metadata"],
    )

    # 3. Generate fixed candidate grid.
    coordinates = generate_patch_coordinates(
        image_size=tuple(original_image.shape[-2:]),
        patch_size=patch_size,
        stride=stride,
    )

    # 4. Select the highest-probability candidates.
    selected = select_top_probability(
        original_coarse_probs,
        coordinates,
        patch_size,
        budget,
    )

    # 5. Run patch U-Net on selected original-resolution crops.
    patch_predictions = []

    for start in range(0, len(selected), patch_batch_size):
        batch_coords = selected[start:start + patch_batch_size]

        batch = torch.stack([
            extract_patch(original_image, coord, patch_size)
            for coord in batch_coords
        ]).to(device)

        patch_logits = patch_model(batch)

        expected_shape = (
            len(batch_coords), 1, patch_size, patch_size
        )
        if patch_logits.shape != expected_shape:
            raise ValueError("Unexpected patch model output shape")

        patch_predictions.append(torch.sigmoid(patch_logits))

    if patch_predictions:
        patch_probs = torch.cat(patch_predictions, dim=0)
    else:
        patch_probs = original_coarse_probs.new_empty(
            (0, 1, patch_size, patch_size)
        )

    # 6. Merge refined patches with the restored coarse map.
    merged_probs = merge_patch_predictions(
        coarse_probs=original_coarse_probs,
        patch_probs=patch_probs,
        coordinates=selected,
    )

    return {
        "coarse_probs": original_coarse_probs,
        "final_probs": merged_probs,
        "selected_coordinates": selected,
        "candidate_count": len(coordinates),
    }
