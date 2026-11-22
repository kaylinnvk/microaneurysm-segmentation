"""Focused tests for FOV filtering and deterministic candidate caching."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from src.data_processing.cache import load_cache
from src.data_processing.datasets import PatchDataset, RetinalDataset
from src.data_processing.patches import filter_fov_coordinates


def _write_manifest(root, rows, split="train"):
    path = root / "data" / "splits" / "ddr" / f"{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("image_id", "image_path", "mask_path"))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def fov_dataset(tmp_path):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :4] = (40, 20, 10)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[1, 1] = 255
    image_path = tmp_path / "data/raw/ddr/images/train/a.png"
    mask_path = tmp_path / "data/raw/ddr/masks/train/a.tif"
    image_path.parent.mkdir(parents=True)
    mask_path.parent.mkdir(parents=True)
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    _write_manifest(tmp_path, [{
        "image_id": "a", "image_path": image_path.relative_to(tmp_path).as_posix(),
        "mask_path": mask_path.relative_to(tmp_path).as_posix(),
    }])
    return tmp_path


def _coordinates(dataset):
    return [(patch["image_id"], patch["x"], patch["y"]) for patch in dataset.patches]


def test_fov_filter_uses_rgb_integral_coverage_and_keeps_coordinates():
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[:, :4] = (14, 0, 0)
    coordinates = [(0, 0), (4, 0)]
    assert filter_fov_coordinates(image, coordinates, 4, 0.5) == [(0, 0)]
    assert filter_fov_coordinates(image, coordinates, 4, 0.0) == coordinates


def test_default_patch_dataset_never_applies_fov_filter(fov_dataset, monkeypatch):
    monkeypatch.setattr(
        "src.data_processing.datasets.filter_fov_coordinates",
        lambda *args, **kwargs: pytest.fail("default patch dataset applied FOV filtering"),
    )
    dataset = PatchDataset(
        "ddr", "train", sampling="grid", patch_size=4, stride=4,
        root=fov_dataset,
    )
    assert _coordinates(dataset) == [("a", 0, 0), ("a", 4, 0), ("a", 0, 4), ("a", 4, 4)]


def test_cache_miss_hit_and_balanced_reuse(fov_dataset, monkeypatch):
    kwargs = {
        "root": fov_dataset, "patch_size": 4, "stride": 4,
        "min_retina_coverage": 0.1,
    }
    uncached = PatchDataset("ddr", "train", sampling="grid", cache=False, **kwargs)
    cached = PatchDataset("ddr", "train", sampling="grid", cache=True, **kwargs)
    assert _coordinates(cached) == _coordinates(uncached)
    cache_files = list((fov_dataset / "data/cache/patch_indices").glob("*.json"))
    assert len(cache_files) == 1

    monkeypatch.setattr(
        "src.data_processing.datasets.filter_fov_coordinates",
        lambda *args, **kwargs: pytest.fail("cache hit recomputed FOV"),
    )
    hit = PatchDataset("ddr", "train", sampling="grid", cache=True, **kwargs)
    balanced = PatchDataset(
        "ddr", "train", sampling="balanced", patches_per_image=2,
        positive_fraction=0.5, seed=99, cache=True, **kwargs,
    )
    assert _coordinates(hit) == _coordinates(cached)
    assert len(balanced) == 2
    assert len(list((fov_dataset / "data/cache/patch_indices").glob("*.json"))) == 1


def test_cache_recovery_and_parameter_invalidation(fov_dataset):
    kwargs = {
        "root": fov_dataset, "patch_size": 4, "stride": 4,
        "min_retina_coverage": 0.1,
    }
    PatchDataset("ddr", "train", sampling="grid", **kwargs)
    cache_file = next((fov_dataset / "data/cache/patch_indices").glob("*.json"))
    cache_file.write_text(json.dumps({"version": 2, "coordinates": {"a": [[999, 0]]}}))
    regenerated = PatchDataset("ddr", "train", sampling="grid", **kwargs)
    assert len(regenerated) == 2
    assert load_cache(cache_file)["a"] == [[0, 0], [0, 4]]
    assert len(list((fov_dataset / "data/cache/patch_indices").glob("*.json"))) == 1

    PatchDataset("ddr", "train", sampling="grid", patch_size=4, stride=2,
                 min_retina_coverage=0.1, root=fov_dataset)
    assert len(list((fov_dataset / "data/cache/patch_indices").glob("*.json"))) == 2


def test_cache_disabled_does_not_write(fov_dataset):
    PatchDataset("ddr", "train", sampling="grid", patch_size=4, stride=4,
                 min_retina_coverage=0.1, cache=False, root=fov_dataset)
    assert not (fov_dataset / "data/cache").exists()


def test_manifest_duplicate_ids_and_split_leakage_are_rejected(fov_dataset):
    row = {
        "image_id": "a", "image_path": "data/raw/ddr/images/train/a.png",
        "mask_path": "data/raw/ddr/masks/train/a.tif",
    }
    _write_manifest(fov_dataset, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        RetinalDataset("ddr", "train", root=fov_dataset)

    _write_manifest(fov_dataset, [row])
    _write_manifest(fov_dataset, [row], split="valid")
    with pytest.raises(ValueError, match="leakage"):
        PatchDataset("ddr", "train", sampling="grid", patch_size=4,
                     stride=4, root=fov_dataset)
