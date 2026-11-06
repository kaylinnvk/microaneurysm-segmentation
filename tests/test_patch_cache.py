"""Tests for cropped-patch disk caching."""

import os

import numpy as np
import pytest
import torch
from PIL import Image

from src.data_processing.datasets import PatchDataset
from src.data_processing.patch_cache import PatchDiskCache


@pytest.fixture
def patch_setup(tmp_path):
    """Create a tiny image, mask, and patch entry."""
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"

    # Synthetic 12x12 RGB retinal image.
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[..., 0] = 120
    image[..., 1] = 60
    image[..., 2] = 30

    # Synthetic binary MA mask.
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[4:6, 3:5] = 255

    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    entry = {
        "image_id": "test_image",
        "image_path": image_path,
        "mask_path": mask_path,
        "x": 2,
        "y": 3,
    }

    return {
        "entry": entry,
        "cache_dir": tmp_path / "cache",
    }


def make_dataset(setup, use_cache):
    """Create a minimal PatchDataset for testing __getitem__."""
    ds = PatchDataset.__new__(PatchDataset)

    ds.patches = [setup["entry"]]
    ds.patch_size = 4
    ds.transform = None

    ds.patch_disk_cache = (
        PatchDiskCache(setup["cache_dir"])
        if use_cache
        else None
    )

    return ds


def get_cache_path(dataset):
    """Return the expected disk-cache path."""
    entry = dataset.patches[0]

    return dataset.patch_disk_cache.path_for(
        entry["image_path"],
        entry["mask_path"],
        entry["x"],
        entry["y"],
        dataset.patch_size,
    )


def assert_samples_equal(a, b):
    """Verify all returned sample fields match."""
    assert a["image_id"] == b["image_id"]

    assert torch.equal(
        a["coordinate"],
        b["coordinate"],
    )

    assert torch.equal(
        a["image"],
        b["image"],
    )

    assert torch.equal(
        a["mask"],
        b["mask"],
    )


# --------------------------------------------------
# Test 1: Cached and uncached outputs are identical
# --------------------------------------------------

def test_cached_uncached_equality(patch_setup):
    uncached = make_dataset(patch_setup, use_cache=False)
    cached = make_dataset(patch_setup, use_cache=True)

    original = uncached[0]

    # First access creates the cache.
    first_cached = cached[0]

    cache_path = get_cache_path(cached)
    assert cache_path.exists()

    # Second access should reuse the cached patch.
    second_cached = cached[0]

    assert_samples_equal(original, first_cached)
    assert_samples_equal(original, second_cached)

    assert first_cached["image"].shape == (3, 4, 4)
    assert first_cached["mask"].shape == (1, 4, 4)

    assert first_cached["image"].dtype == torch.float32
    assert first_cached["mask"].dtype == torch.float32


# --------------------------------------------------
# Test 2: Source changes invalidate cached patches
# --------------------------------------------------

@pytest.mark.parametrize("source", ["image", "mask"])
def test_cache_invalidation(patch_setup, source):
    cached = make_dataset(patch_setup, use_cache=True)

    original = cached[0]
    old_cache_path = get_cache_path(cached)

    assert old_cache_path.exists()

    source_path = patch_setup["entry"][
        f"{source}_path"
    ]

    # Modify the original source file.
    with Image.open(source_path) as img:
        array = np.array(img)

    if source == "image":
        array[4, 3, 0] = 240
    else:
        array[4, 3] = 0

    Image.fromarray(array).save(source_path)

    # Force a distinct modification timestamp.
    stat = source_path.stat()
    new_mtime = stat.st_mtime_ns + 2_000_000_000

    os.utime(
        source_path,
        ns=(new_mtime, new_mtime),
    )

    new_cache_path = get_cache_path(cached)

    # Source modification must change the cache key.
    assert new_cache_path != old_cache_path

    # Fetching the patch should use updated source data.
    updated = cached[0]

    assert new_cache_path.exists()

    if source == "image":
        assert not torch.equal(
            original["image"],
            updated["image"],
        )
    else:
        assert not torch.equal(
            original["mask"],
            updated["mask"],
        )

    # Updated cached output must match uncached output.
    uncached = make_dataset(
        patch_setup,
        use_cache=False,
    )

    assert_samples_equal(updated, uncached[0])


# --------------------------------------------------
# Test 3: Corrupted cache files recover correctly
# --------------------------------------------------

def test_corrupted_cache_recovery(patch_setup):
    cached = make_dataset(patch_setup, use_cache=True)
    uncached = make_dataset(patch_setup, use_cache=False)

    expected = uncached[0]

    # Populate a valid cache.
    cached[0]

    cache_path = get_cache_path(cached)
    assert cache_path.exists()

    # Simulate file corruption.
    cache_path.write_bytes(b"corrupted cache data")

    # Loader should reject the corrupted file.
    assert cached.patch_disk_cache.load(cache_path) is None

    # Dataset should regenerate the patch.
    recovered = cached[0]

    assert_samples_equal(expected, recovered)

    # The replacement cache should be readable.
    assert cached.patch_disk_cache.load(cache_path) is not None


def test_augmentation_after_caching(patch_setup):
    """Ensure caching stores raw patches, not augmented patches."""
    import albumentations as A

    # 1. Create a cached dataset without augmentation.
    original_ds = make_dataset(
        patch_setup,
        use_cache=True,
    )

    original = original_ds[0]

    # 2. Create another dataset using the same cache,
    #    but with a guaranteed horizontal flip.
    augmented_ds = make_dataset(
        patch_setup,
        use_cache=True,
    )

    augmented_ds.transform = A.Compose([
        A.HorizontalFlip(p=1.0),
    ])

    flipped = augmented_ds[0]

    # 3. Verify image and mask are flipped correctly.
    expected_image = torch.flip(
        original["image"],
        dims=[2],
    )

    expected_mask = torch.flip(
        original["mask"],
        dims=[2],
    )

    assert torch.equal(
        flipped["image"],
        expected_image,
    )

    assert torch.equal(
        flipped["mask"],
        expected_mask,
    )

    # 4. Verify cached data is still unaugmented.
    cache_path = get_cache_path(original_ds)

    cached_image, cached_mask = (
        original_ds.patch_disk_cache.load(cache_path)
    )

    expected_raw_image = (
        original["image"]
        .permute(1, 2, 0)
        .mul(255)
        .to(torch.uint8)
        .numpy()
    )

    expected_raw_mask = (
        original["mask"][0]
        .to(torch.uint8)
        .numpy()
    )

    assert np.array_equal(
        cached_image,
        expected_raw_image,
    )

    assert np.array_equal(
        cached_mask,
        expected_raw_mask,
    )

    # 5. Repeated access with no augmentation
    #    should still return the original patch.
    original_again = original_ds[0]

    assert_samples_equal(original, original_again)