"""Two-stage microaneurysm segmentation inference pipeline."""

from collections.abc import Callable

import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.patches import (
    extract_patch,
    generate_patch_coordinates,
)
from src.evaluation.merging import merge_patch_predictions
from src.evaluation.valid_region_metrics import estimate_retinal_fov
from src.selection.strategies import select_probability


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
    selector: Callable = select_probability,
    *,
    export_fov_mask: bool = False,
    mask_threshold: float = 0.5,
) -> dict:
    """Run coarse prediction, patch selection, refinement and merging.

    Expects single-image, unbatched samples from RetinalDataset.
    Both models must be on the same device.
    When requested, final_mask is a binary prediction restricted to the retinal FOV.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    if stride <= 0 or stride > patch_size:
        raise ValueError("stride must be between 1 and patch_size")

    if patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be positive")
    if export_fov_mask and not 0 <= mask_threshold <= 1:
        raise ValueError("mask_threshold must be in [0, 1]")

    if coarse_sample["image_id"] != original_sample["image_id"]:
        raise ValueError("Coarse and original samples must match")

    device = next(coarse_model.parameters()).device
    patch_device = next(patch_model.parameters()).device
    if patch_device != device:
        raise ValueError(
            "Coarse and patch models must be on the same device; "
            f"got coarse={device} and patch={patch_device}"
        )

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

    expected_original_shape = (1, *original_image.shape[-2:])

    if original_coarse_probs.shape != expected_original_shape:
        raise ValueError(
            f"Restored probability map shape "
            f"{tuple(original_coarse_probs.shape)} does not match "
            f"expected shape {expected_original_shape}"
        )

    # 3. Generate fixed candidate grid.
    coordinates = generate_patch_coordinates(
        image_size=tuple(original_image.shape[-2:]),
        patch_size=patch_size,
        stride=stride,
    )

    # 4. Select candidates using the supplied strategy.
    selected = selector(
        original_coarse_probs,
        coordinates,
        patch_size,
        budget,
    )

    if len(selected) > min(budget, len(coordinates)):
        raise ValueError("Selector returned too many patches")

    if len(set(selected)) != len(selected):
        raise ValueError("Selector returned duplicate coordinates")

    if not set(selected).issubset(set(coordinates)):
        raise ValueError("Selector returned invalid coordinates")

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

    output = {
        "coarse_probs": original_coarse_probs,
        "final_probs": merged_probs,
        "selected_coordinates": selected,
        "candidate_count": len(coordinates),
    }
    if export_fov_mask:
        fov = estimate_retinal_fov(original_image).to(merged_probs.device)
        output["final_mask"] = (merged_probs >= mask_threshold) & fov
    return output
