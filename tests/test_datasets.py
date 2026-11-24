"""Tests for the retinal image and patch dataset loaders."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.data_processing.datasets import PatchDataset, RetinalDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create two RGB images, binary masks, and DDR/IDRiD manifests."""
    rows = []
    for index, (width, height) in enumerate(((12, 8), (8, 8))):
        image_path = tmp_path / "data/raw/ddr/images/train" / f"sample_{index}.jpg"
        mask_path = tmp_path / "data/raw/ddr/masks/train/microaneurysms" / f"sample_{index}.tif"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), (120, 80, 60)).save(image_path)
        mask = np.zeros((height, width), dtype=np.uint8)
        if index == 0:
            mask[1:3, 2:4] = 255
        Image.fromarray(mask).save(mask_path)
        rows.append({
            "image_id": f"sample_{index}",
            "image_path": image_path.relative_to(tmp_path).as_posix(),
            "mask_path": mask_path.relative_to(tmp_path).as_posix(),
        })

    for dataset in ("ddr", "idrid"):
        split_dir = tmp_path / "data/splits" / dataset
        split_dir.mkdir(parents=True)
        with (split_dir / "train.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return tmp_path


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_retinal_dataset_coarse_mode(tiny_dataset, dataset):
    ds = RetinalDataset(dataset, "train", mode="coarse", image_size=(8, 12), root=tiny_dataset)
    sample = ds[0]

    assert len(ds) == 2
    assert sample["image"].shape == (3, 8, 12)
    assert sample["mask"].shape == (1, 8, 12)
    assert sample["valid_mask"].shape == (1, 8, 12)
    assert sample["image"].dtype == sample["mask"].dtype == torch.float32
    assert torch.all((sample["image"] >= 0) & (sample["image"] <= 1))
    assert torch.equal(sample["mask"], (sample["mask"] > 0).float())
    assert torch.equal(sample["valid_mask"], (sample["valid_mask"] > 0).float())
    assert sample["valid_mask"].sum() == 96
    assert sample["image_id"] == "sample_0"
    assert sample["metadata"] == {
        "original_size": (8, 12), "resized_size": (8, 12),
        "scale_x": 1.0, "scale_y": 1.0, "padding": (0, 0, 0, 0),
    }


def test_retinal_dataset_coarse_metadata_and_dataloader(tiny_dataset):
    ds = RetinalDataset("ddr", "train", mode="coarse", image_size=(12, 12), root=tiny_dataset)
    sample = ds[0]
    assert sample["metadata"]["resized_size"] == (8, 12)
    assert sample["metadata"]["padding"] == (2, 0, 2, 0)
    assert sample["valid_mask"].sum() == 96

    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
    assert batch["image"].shape == (2, 3, 12, 12)
    assert batch["mask"].shape == (2, 1, 12, 12)
    assert batch["valid_mask"].shape == (2, 1, 12, 12)
    assert batch["image_id"] == ["sample_0", "sample_1"]


def test_coarse_evaluation_keeps_original_annotation(tiny_dataset):
    original = RetinalDataset("ddr", "train", mode="original", root=tiny_dataset)[0]
    dataset = RetinalDataset("ddr", "train", image_size=(9, 9), root=tiny_dataset,
                             include_original_mask=True)
    sample = dataset[0]
    assert sample["image_id"] == original["image_id"]
    assert sample["mask"].shape == (1, 9, 9)
    assert torch.equal(sample["original_mask"], original["mask"])


@pytest.mark.parametrize("dataset", ["ddr", "idrid"])
def test_retinal_dataset_original_mode(tiny_dataset, dataset):
    sample = RetinalDataset(dataset, "train", mode="original", root=tiny_dataset)[0]
    assert sample["image"].shape == (3, 8, 12)
    assert sample["mask"].shape == sample["valid_mask"].shape == (1, 8, 12)
    assert sample["mask"].sum() == 4
    assert torch.all(sample["valid_mask"] == 1)
    assert sample["metadata"] == {
        "original_size": (8, 12), "resized_size": (8, 12),
        "scale_x": 1.0, "scale_y": 1.0, "padding": (0, 0, 0, 0),
    }


@pytest.mark.parametrize(
    ("dataset", "split", "mode"),
    [("unknown", "train", "coarse"), ("idrid", "valid", "coarse"), ("ddr", "train", "invalid")],
)
def test_retinal_dataset_validation(dataset, split, mode):
    with pytest.raises(ValueError):
        RetinalDataset(dataset, split, mode=mode)


def test_patch_dataset_grid_and_dataloader(tiny_dataset):
    ds = PatchDataset("ddr", "train", sampling="grid", patch_size=4, stride=4, root=tiny_dataset)
    assert len(ds) == 10  # Six patches for 12x8, four for 8x8.
    sample = ds[0]
    assert sample["image"].shape == (3, 4, 4)
    assert sample["mask"].shape == (1, 4, 4)
    assert sample["mask"].sum() == 4
    assert sample["coordinate"].tolist() == [0, 0]
    assert sample["image_id"] == "sample_0"

    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
    assert batch["image"].shape == (2, 3, 4, 4)
    assert batch["mask"].shape == (2, 1, 4, 4)
    assert batch["coordinate"].shape == (2, 2)


def test_patch_dataset_balanced_sampling(tiny_dataset):
    ds = PatchDataset(
        "ddr", "train", sampling="balanced", patch_size=4, stride=4,
        patches_per_image=2, positive_fraction=0.5, root=tiny_dataset,
    )
    assert len(ds) == 4
    assert any(ds[index]["mask"].sum() > 0 for index in range(len(ds)))


@pytest.mark.parametrize(
    ("dataset", "split", "mode"),
    [
        ("ddr", "train", "coarse"),
        ("idrid", "train", "original"),
    ],
)
def test_real_dataset_integration_when_available(dataset, split, mode):
    """Keep a smoke test for local raw data without requiring it in CI."""
    manifest = PROJECT_ROOT / "data/splits" / dataset / f"{split}.csv"
    with manifest.open(newline="", encoding="utf-8") as file:
        sample_paths = next(csv.DictReader(file))
    if not all((PROJECT_ROOT / sample_paths[key]).is_file() for key in ("image_path", "mask_path")):
        pytest.skip(f"First {dataset.upper()} image or mask is not available")
    sample = RetinalDataset(dataset, split, mode=mode)[0]
    assert sample["image"].shape[0] == 3
    assert sample["mask"].shape[0] == sample["valid_mask"].shape[0] == 1
