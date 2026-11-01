"""Generate CSV manifests from existing DDR and IDRiD splits."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SPLITS = {
    "ddr": ["train", "valid", "test"],
    "idrid": ["train", "test"],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".tif", ".tiff"}


def image_id(path):
    """Extract the image identifier from its filename."""
    return path.stem


def mask_id(path):
    """Remove the expected IDRiD _MA suffix, if present."""
    stem = path.stem
    return stem[:-3] if stem.upper().endswith("_MA") else stem


def relative_path(path):
    return path.relative_to(ROOT).as_posix()


def generate_split(dataset, split):
    base = DATA / "raw" / dataset
    image_dir = base / "images" / split
    mask_dir = base / "masks" / split / "microaneurysms"

    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Missing image or mask directory: {dataset}/{split}"
        )

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    masks = sorted(
        p for p in mask_dir.iterdir()
        if p.is_file() and p.suffix.lower() in MASK_EXTENSIONS
    )

    image_ids = [image_id(p) for p in images]
    mask_ids = [mask_id(p) for p in masks]

    if len(set(image_ids)) != len(image_ids):
        raise ValueError(f"Duplicate image IDs: {dataset}/{split}")

    if len(set(mask_ids)) != len(mask_ids):
        raise ValueError(f"Duplicate mask IDs: {dataset}/{split}")

    mask_lookup = {
        mask_id(path): path for path in masks
    }

    rows = []
    for image in images:
        identifier = image_id(image)
        mask = mask_lookup.get(identifier)

        rows.append({
            "image_id": identifier,
            "image_path": relative_path(image),
            "mask_path": relative_path(mask) if mask else "",
            "has_mask": mask is not None,
        })

    unmatched_masks = sorted(set(mask_ids) - set(image_ids))
    if unmatched_masks:
        raise ValueError(
            f"{dataset}/{split}: masks without images: "
            f"{unmatched_masks[:10]}"
        )

    output = DATA / "splits" / dataset / f"{split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "image_path",
                "mask_path",
                "has_mask",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    missing = sum(not row["has_mask"] for row in rows)

    print(
        f"{dataset}/{split}: "
        f"{len(images)} images, "
        f"{len(masks)} masks, "
        f"{missing} missing masks"
    )

    if missing:
        print("  WARNING: Check missing mask conventions!")

    print(f"  Saved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    for dataset, splits in SPLITS.items():
        for split in splits:
            generate_split(dataset, split)
