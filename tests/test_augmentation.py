"""Tests for training-only retinal image and patch augmentation.

Assumes:
- Both RetinalDataset and PatchDataset accept ``transform=None``.
- The transform is an Albumentations-style callable accepting image + mask;
  RetinalDataset also applies geometry to ``valid_mask``.
- Augmentation is rejected for non-DDR-training data (and non-balanced patches).

Run from the repository root:
    uv run pytest tests/test_augmentation.py -v
"""

import csv

import albumentations as A
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data_processing.datasets import PatchDataset, RetinalDataset
from src.data_processing.augmentation import get_augmentation


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create an asymmetric RGB image and an MA mask with known coordinates."""
    height, width = 8, 12
    yy, xx = np.mgrid[:height, :width]
    image = np.stack(
        [20 + 8 * xx, 30 + 7 * yy, 40 + 2 * xx + 3 * yy], axis=-1
    ).astype(np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[1:3, 2:4] = 255  # Four MA pixels in the first 4x4 patch.

    image_path = tmp_path / "data/raw/ddr/images/train/sample.jpg"
    mask_path = tmp_path / "data/raw/ddr/masks/train/microaneurysms/sample.tif"
    image_path.parent.mkdir(parents=True)
    mask_path.parent.mkdir(parents=True)
    Image.fromarray(image).save(image_path, quality=100, subsampling=0)
    Image.fromarray(mask).save(mask_path)

    row = {
        "image_id": "sample",
        "image_path": image_path.relative_to(tmp_path).as_posix(),
        "mask_path": mask_path.relative_to(tmp_path).as_posix(),
    }
    split_dir = tmp_path / "data/splits/ddr"
    split_dir.mkdir(parents=True)
    with (split_dir / "train.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    return tmp_path


def flip_horizontal():
    """A deterministic spatial transform avoids flaky random augmentation tests."""
    return A.Compose([A.HorizontalFlip(p=1.0)])


def test_coarse_geometric_policy_keeps_padded_targets_aligned(tiny_dataset):
    options = dict(mode="coarse", image_size=(12, 12), root=tiny_dataset)
    base = RetinalDataset("ddr", "train", **options)[0]
    transform = get_augmentation("train", geometric=True, photometric=False)
    dataset = RetinalDataset("ddr", "train", transform=transform, **options)
    keys = ("image", "mask", "valid_mask")
    # Enumerate the eight possible orientations of this asymmetric square.
    expected = [
        tuple(torch.rot90(base[key].flip([-1]) if flip else base[key], k, [-2, -1])
              for key in keys)
        for flip in (False, True) for k in range(4)
    ]
    transform.set_random_seed(42)
    seen = set()
    for _ in range(32):
        sample = dataset[0]
        matches = [i for i, orientation in enumerate(expected)
                   if all(torch.equal(sample[key], value)
                          for key, value in zip(keys, orientation))]
        assert len(matches) == 1
        seen.update(matches)
    assert len(seen) > 1


def test_retinal_original_flips_image_and_ma_mask_together(tiny_dataset):
    base = RetinalDataset(
        "ddr", "train", mode="original", root=tiny_dataset
    )[0]
    augmented = RetinalDataset(
        "ddr", "train", mode="original", root=tiny_dataset,
        transform=flip_horizontal(),
    )[0]

    assert torch.equal(augmented["image"], torch.flip(base["image"], dims=[-1]))
    assert torch.equal(augmented["mask"], torch.flip(base["mask"], dims=[-1]))
    assert torch.equal(augmented["valid_mask"], base["valid_mask"])
    assert augmented["mask"].sum().item() == 4
    assert augmented["image_id"] == base["image_id"]


def test_retinal_coarse_augmentation_transforms_valid_mask(tiny_dataset):
    """Padding / valid_mask must undergo the same geometry as the input."""
    base = RetinalDataset(
        "ddr", "train", mode="coarse", image_size=(12, 12),
        root=tiny_dataset,
    )[0]
    augmented = RetinalDataset(
        "ddr", "train", mode="coarse", image_size=(12, 12),
        root=tiny_dataset,
        transform=A.Compose([A.Transpose(p=1.0)]),
    )[0]

    assert torch.equal(augmented["image"], base["image"].transpose(-2, -1))
    assert torch.equal(augmented["mask"], base["mask"].transpose(-2, -1))
    assert torch.equal(
        augmented["valid_mask"], base["valid_mask"].transpose(-2, -1)
    )
    assert augmented["valid_mask"].sum().item() == 96
    assert set(torch.unique(augmented["valid_mask"]).tolist()) <= {0.0, 1.0}


def test_photometric_augmentation_changes_only_image(tiny_dataset):
    """Color/exposure perturbations must never modify target masks."""
    baseline = RetinalDataset("ddr", "train", mode="original", root=tiny_dataset)[0]
    brightness = A.Compose([
        A.RandomBrightnessContrast(
            brightness_range=(0.2, 0.2),
            contrast_range=(0.0, 0.0),
            p=1.0,
        )
    ])
    augmented = RetinalDataset(
        "ddr", "train", mode="original", root=tiny_dataset,
        transform=brightness,
    )[0]

    assert not torch.equal(augmented["image"], baseline["image"])
    assert torch.equal(augmented["mask"], baseline["mask"])
    assert torch.equal(augmented["valid_mask"], baseline["valid_mask"])
    assert torch.isfinite(augmented["image"]).all()
    assert ((augmented["image"] >= 0) & (augmented["image"] <= 1)).all()


def test_patch_augmentation_flips_cropped_patch_but_keeps_coordinates(tiny_dataset):
    """Training augmentation happens after extraction, not to grid coordinates."""
    kwargs = dict(
        dataset="ddr", split="train", sampling="balanced", patch_size=4,
        stride=4, patches_per_image=1, positive_fraction=1.0,
        seed=42, root=tiny_dataset,
    )
    baseline = PatchDataset(**kwargs)
    augmented = PatchDataset(**kwargs, transform=flip_horizontal())

    assert len(baseline) == len(augmented) == 1
    original = baseline[0]
    changed = augmented[0]
    assert torch.equal(changed["image"], torch.flip(original["image"], [-1]))
    assert torch.equal(changed["mask"], torch.flip(original["mask"], [-1]))
    assert changed["mask"].sum().item() == original["mask"].sum().item() == 4
    assert torch.equal(changed["coordinate"], original["coordinate"])
    assert changed["image_id"] == original["image_id"]


@pytest.mark.parametrize(
    "dataset,split",
    [("ddr", "valid"), ("ddr", "test"), ("idrid", "train"), ("idrid", "test")],
)
def test_retinal_random_augmentation_not_allowed_on_eval_data(
    tiny_dataset, dataset, split
):
    with pytest.raises(ValueError, match="augment|transform|train|DDR"):
        RetinalDataset(
            dataset, split, mode="original", root=tiny_dataset,
            transform=flip_horizontal(),
        )


@pytest.mark.parametrize(
    "dataset,split,sampling",
    [
        ("ddr", "valid", "grid"),
        ("ddr", "test", "grid"),
        ("idrid", "test", "grid"),
        ("ddr", "train", "grid"),
    ],
)
def test_patch_random_augmentation_not_allowed_for_grid_or_eval(
    tiny_dataset, dataset, split, sampling
):
    with pytest.raises(ValueError, match="augment|transform|train|balanced|DDR"):
        PatchDataset(
            dataset, split, sampling=sampling, patch_size=4, stride=4,
            root=tiny_dataset, transform=flip_horizontal(),
        )


def test_augmented_patch_dataloader_batch(tiny_dataset):
    ds = PatchDataset(
        "ddr", "train", sampling="balanced", patch_size=4, stride=4,
        patches_per_image=2, positive_fraction=0.5, root=tiny_dataset,
        transform=flip_horizontal(),
    )
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
    assert batch["image"].shape == (2, 3, 4, 4)
    assert batch["mask"].shape == (2, 1, 4, 4)
    assert batch["coordinate"].shape == (2, 2)
    assert batch["image"].dtype == batch["mask"].dtype == torch.float32
    assert torch.all((batch["mask"] == 0) | (batch["mask"] == 1))


def test_no_augmentation_remains_deterministic(tiny_dataset):
    """Existing callers without transform must behave exactly as before."""
    ds = RetinalDataset(
        "ddr", "train", mode="coarse", image_size=(12, 12),
        root=tiny_dataset,
    )
    first, second = ds[0], ds[0]
    for key in ("image", "mask", "valid_mask"):
        assert torch.equal(first[key], second[key])
