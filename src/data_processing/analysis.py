"""Analyze microaneurysm annotation preservation after downsampling."""

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def count_preserved_components(
    mask: Image.Image,
    target_size: tuple[int, int],
) -> dict:
    """Track original connected components through nearest-neighbor resizing.

    Args:
        mask: Original single-channel MA annotation mask.
        target_size: (height, width) of the coarse canvas.

    Returns:
        Counts of original and preserved connected components.
    """
    mask_array = (np.asarray(mask) > 0).astype(np.uint8)

    # Component 0 is the background.
    count, labels = cv2.connectedComponents(
        mask_array, connectivity=8
    )
    original_count = count - 1

    original_w, original_h = mask.size
    target_h, target_w = target_size

    if target_h <= 0 or target_w <= 0:
        raise ValueError("Target dimensions must be positive")

    scale = min(
        target_w / original_w,
        target_h / original_h,
    )

    resized_w = min(
        target_w, max(1, round(original_w * scale))
    )
    resized_h = min(
        target_h, max(1, round(original_h * scale))
    )

    # Resize component IDs, not just a binary mask.
    # This tells us exactly which original components survive.
    label_image = Image.fromarray(labels.astype(np.int32))

    resized_labels = np.asarray(
        label_image.resize(
            (resized_w, resized_h),
            resample=Image.Resampling.NEAREST,
        )
    )

    surviving_ids = np.unique(resized_labels)
    preserved_count = int(np.count_nonzero(surviving_ids))

    return {
        "original_regions": original_count,
        "preserved_regions": preserved_count,
        "lost_regions": original_count - preserved_count,
        "original_positive_pixels": int(mask_array.sum()),
        "resized_positive_pixels": int(
            np.count_nonzero(resized_labels)
        ),
    }


def analyze_split(
    dataset: str = "ddr",
    split: str = "train",
    resolutions: tuple[int, ...] = (512, 768, 1024, 1280),
    root: Path = PROJECT_ROOT,
) -> list[dict]:
    """Analyze a dataset split at several coarse resolutions."""
    # Restrict this exploratory analysis to training data.
    if split != "train":
        raise ValueError("Use training data for resolution selection")

    root = Path(root)
    manifest = (
        root / "data" / "splits" / dataset / f"{split}.csv"
    )

    with manifest.open(newline="", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))

    results = []

    for index, sample in enumerate(samples, start=1):
        if not sample["mask_path"]:
            raise ValueError(
                f"Missing mask: {sample['image_id']}"
            )

        mask_path = root / sample["mask_path"]

        with Image.open(mask_path) as img:
            mask = img.copy()

        for size in resolutions:
            stats = count_preserved_components(
                mask, (size, size)
            )

            results.append({
                "image_id": sample["image_id"],
                "resolution": size,
                **stats,
            })

        if index % 50 == 0 or index == len(samples):
            print(f"Processed {index}/{len(samples)} images")

    return results


def summarize_results(results: list[dict]) -> list[dict]:
    """Calculate dataset-wide preservation for each resolution."""
    summary = []

    for resolution in sorted({r["resolution"] for r in results}):
        subset = [
            r for r in results
            if r["resolution"] == resolution
        ]

        original = sum(r["original_regions"] for r in subset)
        preserved = sum(r["preserved_regions"] for r in subset)
        lost = original - preserved

        summary.append({
            "resolution": resolution,
            "images": len(subset),
            "original_regions": original,
            "preserved_regions": preserved,
            "lost_regions": lost,
            "preservation_rate": (
                preserved / original if original else float("nan")
            ),
            "relative_input_pixels": (
                resolution**2 / 1024**2
            ),
        })

    return summary
