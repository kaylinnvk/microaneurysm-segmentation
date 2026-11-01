"""Validate DDR and IDRiD image-mask pairs."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]

SPLITS = {
    "ddr": ["train", "valid", "test"],
    "idrid": ["train", "test"],
}

EXPECTED_VALUES = {
    "ddr": {0, 255},
    "idrid": {0, 1},
}


def validate_split(dataset, split):
    manifest = ROOT / "data" / "splits" / dataset / f"{split}.csv"

    stats = Counter()
    errors = []

    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        stats["images"] += 1

        image_path = ROOT / row["image_path"]
        mask_path = ROOT / row["mask_path"] if row["mask_path"] else None

        if not image_path.is_file():
            errors.append(f"{row['image_id']}: image missing")
            continue

        if mask_path is None:
            stats["missing_masks"] += 1
            continue

        if not mask_path.is_file():
            errors.append(f"{row['image_id']}: mask missing")
            continue

        try:
            with Image.open(image_path) as image:
                image.load()
                image_size = image.size

            with Image.open(mask_path) as mask:
                mask_array = np.asarray(mask)

            if image_size != (mask_array.shape[1], mask_array.shape[0]):
                errors.append(f"{row['image_id']}: dimension mismatch")

            values = set(np.unique(mask_array).tolist())
            if not values.issubset(EXPECTED_VALUES[dataset]):
                errors.append(
                    f"{row['image_id']}: unexpected mask values {values}"
                )

            stats["masks"] += 1
            if not np.any(mask_array):
                stats["empty_masks"] += 1

        except (OSError, ValueError, UnidentifiedImageError) as exc:
            errors.append(f"{row['image_id']}: {exc}")

    print(f"\n{dataset.upper()} / {split}")
    print(f"  Images:        {stats['images']}")
    print(f"  Masks:         {stats['masks']}")
    print(f"  Empty masks:   {stats['empty_masks']}")
    print(f"  Missing masks: {stats['missing_masks']}")
    print(f"  Errors:        {len(errors)}")

    for error in errors[:10]:
        print(f"  ERROR: {error}")

    return errors, stats["missing_masks"]


if __name__ == "__main__":
    total_errors = 0
    total_missing = 0

    for dataset, splits in SPLITS.items():
        for split in splits:
            errors, missing = validate_split(dataset, split)
            total_errors += len(errors)
            total_missing += missing

    print("\nValidation completed.")
    print(f"Total errors: {total_errors}")
    print(f"Total missing mask references: {total_missing}")

    if total_errors or total_missing:
        print("Review the issues before training.")
        raise SystemExit(1)
