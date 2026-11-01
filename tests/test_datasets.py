"""Tests for the retinal image dataset loader."""

import csv
import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.data_processing.datasets import RetinalDataset, PatchDataset


@pytest.mark.parametrize(
    "dataset,split,expected_count",
    [
        ("ddr", "train", 383),
        ("ddr", "valid", 149),
        ("ddr", "test", 225),
        ("idrid", "train", 54),
        ("idrid", "test", 27),
    ],
)
def test_dataset_length(dataset, split, expected_count):
    ds = RetinalDataset(dataset, split)
    assert len(ds) == expected_count


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_coarse_mode(dataset):
    ds = RetinalDataset(dataset, "train", mode="coarse")
    sample = ds[0]

    assert sample["image"].shape == (3, 1024, 1024)
    assert sample["mask"].shape == (1, 1024, 1024)

    assert sample["image"].dtype == torch.float32
    assert sample["mask"].dtype == torch.float32

    assert torch.all((sample["image"] >= 0) & (sample["image"] <= 1))
    assert torch.all((sample["mask"] == 0) | (sample["mask"] == 1))

    assert isinstance(sample["image_id"], str)


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_original_mode(dataset):
    ds = RetinalDataset(dataset, "train", mode="original")
    sample = ds[0]

    assert sample["image"].shape[0] == 3
    assert sample["mask"].shape[0] == 1
    assert sample["image"].shape[1:] == sample["mask"].shape[1:]


def test_dataloader():
    ds = RetinalDataset("ddr", "train", mode="coarse")

    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch["image"].shape == (2, 3, 1024, 1024)
    assert batch["mask"].shape == (2, 1, 1024, 1024)
    assert len(batch["image_id"]) == 2


def test_invalid_dataset():
    with pytest.raises(ValueError):
        RetinalDataset("unknown", "train")


def test_invalid_split():
    with pytest.raises(ValueError):
        RetinalDataset("idrid", "valid")


def test_invalid_mode():
    with pytest.raises(ValueError):
        RetinalDataset("ddr", "train", mode="invalid")


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_coarse_metadata(dataset):
    ds = RetinalDataset(dataset, "train", mode="coarse")
    sample = ds[0]

    metadata = sample["metadata"]

    original_h, original_w = metadata["original_size"]
    resized_h, resized_w = metadata["resized_size"]
    top, left, bottom, right = metadata["padding"]

    assert original_h > 0 and original_w > 0
    assert resized_h + top + bottom == 1024
    assert resized_w + left + right == 1024

    assert metadata["scale_x"] == pytest.approx(
        resized_w / original_w
    )
    assert metadata["scale_y"] == pytest.approx(
        resized_h / original_h
    )


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_original_metadata(dataset):
    ds = RetinalDataset(dataset, "train", mode="original")
    sample = ds[0]

    metadata = sample["metadata"]

    assert metadata["original_size"] == metadata["resized_size"]
    assert metadata["scale_x"] == 1.0
    assert metadata["scale_y"] == 1.0
    assert metadata["padding"] == (0, 0, 0, 0)

def test_valid_mask_output():
    ds = RetinalDataset("ddr", "train", mode="coarse")
    sample = ds[0]

    valid = sample["valid_mask"]

    assert valid.shape == (1, 1024, 1024)
    assert valid.dtype == torch.float32
    assert torch.all((valid == 0) | (valid == 1))
    assert valid.sum() > 0

@pytest.fixture
def tiny_patch_dataset(tmp_path):
    """Create a small artificial dataset with two retinal images."""
    image_dir = tmp_path / "data/raw/ddr/images/train"
    mask_dir = tmp_path / "data/raw/ddr/masks/train/microaneurysms"
    split_dir = tmp_path / "data/splits/ddr"

    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    rows = []

    for index in range(2):
        name = f"sample_{index}"

        image = Image.new("RGB", (64, 64), (120, 80, 60))
        image_path = image_dir / f"{name}.jpg"
        image.save(image_path)

        mask = np.zeros((64, 64), dtype=np.uint8)

        # The first image has an annotation.
        # The second image is completely negative.
        if index == 0:
            mask[5:10, 5:10] = 255

        mask_path = mask_dir / f"{name}.tif"
        Image.fromarray(mask).save(mask_path)

        rows.append({
            "image_id": name,
            "image_path": image_path.relative_to(tmp_path).as_posix(),
            "mask_path": mask_path.relative_to(tmp_path).as_posix(),
        })

    with (split_dir / "train.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_id", "image_path", "mask_path"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return tmp_path


def test_patch_dataset_grid(tiny_patch_dataset):
    ds = PatchDataset(
        dataset="ddr",
        split="train",
        sampling="grid",
        patch_size=32,
        stride=32,
        root=tiny_patch_dataset,
    )

    # Four patches per image, two images.
    assert len(ds) == 8

    sample = ds[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["mask"].shape == (1, 32, 32)
    assert sample["coordinate"].shape == (2,)


def test_patch_dataset_balanced(tiny_patch_dataset):
    ds = PatchDataset(
        dataset="ddr",
        split="train",
        sampling="balanced",
        patch_size=32,
        stride=32,
        patches_per_image=2,
        positive_fraction=0.5,
        root=tiny_patch_dataset,
    )

    assert len(ds) == 4

    positives = sum(
        ds[i]["mask"].sum().item() > 0
        for i in range(len(ds))
    )

    assert positives >= 1


def test_patch_dataset_dataloader(tiny_patch_dataset):
    ds = PatchDataset(
        dataset="ddr",
        split="train",
        sampling="grid",
        patch_size=32,
        stride=32,
        root=tiny_patch_dataset,
    )

    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["mask"].shape == (2, 1, 32, 32)
    assert batch["coordinate"].shape == (2, 2)
