"""End-to-end microaneurysm segmentation pipeline.

TODO:
1. Load trained coarse U-Net and patch U-Net.
2. Generate candidate patches using coarse predictions.
3. Score candidates using the chosen selection strategy.
4. Refine selected patches with the patch U-Net.
5. Merge predictions into the full-resolution segmentation.
"""

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.patches import generate_patch_coordinates


def generate_candidates(coarse_probabilities, metadata):
    """Prepare original-resolution candidate coordinates and probabilities."""

    original_probabilities = restore_probability_map(
        coarse_probabilities,
        metadata,
    )

    coordinates = generate_patch_coordinates(
        image_size=metadata["original_size"],
        patch_size=256,
        stride=128,
    )

    return coordinates, original_probabilities