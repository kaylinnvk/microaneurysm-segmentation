"""PyTorch dataset loader for DDR and IDRiD microaneurysm segmentation."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data_processing.cache import (
    load_cache,
    make_cache_key,
    save_cache,
)
from src.data_processing.patches import (
    filter_fov_coordinates,
    generate_patch_coordinates,
    sample_training_coordinates,
)
from src.data_processing.preprocessing import paper_preprocess, resize_and_pad
from src.data_processing.patch_cache import PatchDiskCache


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_SPLITS = {
    "ddr": {"train", "valid", "test"},
    "idrid": {"train", "test"},
}

MANIFEST_COLUMNS = {"image_id", "image_path", "mask_path"}
# Full-grid patch generation is the experiment default.  A positive value is
# an explicit opt-in to the legacy, RGB-derived FOV candidate filter.
DEFAULT_MIN_RETINA_COVERAGE = 0.0


def _binary_mask_tensor(mask):
    return torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)[None, ...])


def _read_manifest(manifest: Path) -> list[dict[str, str]]:
    """Read a manifest and enforce identifiers safe for coordinate caching."""
    with manifest.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not MANIFEST_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid manifest: {manifest}")
        samples = list(reader)

    if not samples:
        raise ValueError(f"No samples found in {manifest}")

    image_ids = [sample["image_id"] for sample in samples]
    if any(not image_id for image_id in image_ids):
        raise ValueError(f"Manifest contains an empty image_id: {manifest}")
    if len(image_ids) != len(set(image_ids)):
        raise ValueError(f"Manifest contains duplicate image_id values: {manifest}")
    if any(not sample["mask_path"] for sample in samples):
        raise ValueError(f"Manifest contains a missing mask path: {manifest}")
    return samples


def _validate_split_isolation(
    root: Path, dataset: str, split: str, samples: list[dict[str, str]]
) -> None:
    """Reject sample identifiers or source images shared by existing splits."""
    current_ids = {sample["image_id"] for sample in samples}
    current_paths = {
        (root / sample["image_path"]).resolve() for sample in samples
    }
    split_dir = root / "data" / "splits" / dataset
    for other_split in DATASET_SPLITS[dataset] - {split}:
        other_manifest = split_dir / f"{other_split}.csv"
        if not other_manifest.is_file():
            continue
        other_samples = _read_manifest(other_manifest)
        if current_ids & {sample["image_id"] for sample in other_samples}:
            raise ValueError(f"Dataset split leakage between {split} and {other_split}")
        other_paths = {
            (root / sample["image_path"]).resolve() for sample in other_samples
        }
        if current_paths & other_paths:
            raise ValueError(f"Dataset split leakage between {split} and {other_split}")


def _valid_cached_coordinates(
    coordinates: object,
    grids: dict[str, set[tuple[int, int]]],
) -> bool:
    """Verify cache entries are complete, unique, integer grid coordinates."""
    if not isinstance(coordinates, dict) or set(coordinates) != set(grids):
        return False
    for image_id, allowed in grids.items():
        entries = coordinates[image_id]
        if not isinstance(entries, list):
            return False
        parsed = []
        for entry in entries:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or any(type(value) is not int for value in entry)
            ):
                return False
            parsed.append(tuple(entry))
        if len(parsed) != len(set(parsed)) or not set(parsed).issubset(allowed):
            return False
    return True


class RetinalDataset(Dataset):
    """Load retinal images and binary microaneurysm masks."""

    def __init__(
        self,
        dataset: str,
        split: str,
        mode: str = "coarse",
        image_size: tuple[int, int] = (1024, 1024),
        root: str | Path = PROJECT_ROOT,
        transform=None,
        include_original_mask: bool = False,
    ):
        if dataset not in DATASET_SPLITS:
            raise ValueError(f"Unknown dataset: {dataset}")

        if split not in DATASET_SPLITS[dataset]:
            raise ValueError(f"Invalid split '{split}' for {dataset}")

        if mode not in {"coarse", "original", "paper"}:
            raise ValueError("mode must be 'coarse', 'original', or 'paper'")

        if len(image_size) != 2 or any(
            not isinstance(s, int) or s <= 0
            for s in image_size
        ):
            raise ValueError(
                "image_size must contain two positive integers"
            )

        if transform is not None and (
            dataset != "ddr" or split != "train"
        ):
            raise ValueError(
                "Random augmentation is only allowed on DDR training data"
            )

        self.dataset = dataset
        self.split = split
        self.mode = mode
        self.image_size = image_size
        self.root = Path(root)
        self.transform = transform
        self.include_original_mask = include_original_mask

        # A caller may pass a plain ``A.Compose`` without declaring the
        # validity map as an additional mask target.  Register it here so
        # every geometric operation applied to the image and lesion mask is
        # also applied to padded-region validity.  ``add_targets`` is the
        # Albumentations API; custom transform callables remain supported.
        if self.transform is not None and hasattr(
            self.transform, "add_targets"
        ):
            self.transform.add_targets({"valid_mask": "mask"})

        manifest = (
            self.root / "data" / "splits" / dataset / f"{split}.csv"
        )

        self.samples = _read_manifest(manifest)
        _validate_split_isolation(self.root, dataset, split, self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image_path = self.root / sample["image_path"]
        mask_path = self.root / sample["mask_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        with Image.open(mask_path) as img:
            mask = img.copy()

        if image.size != mask.size:
            raise ValueError(
                f"Image-mask size mismatch: {sample['image_id']}"
            )

        original_w, original_h = image.size
        # Evaluation needs the untouched annotation after restoring probabilities.
        original_mask = _binary_mask_tensor(mask) if self.include_original_mask else None

        if self.mode == "coarse":
            image, mask, valid_mask, metadata = resize_and_pad(
                image,
                mask,
                target_size=self.image_size,
            )
        elif self.mode == "paper":
            image, mask, valid_mask, metadata = paper_preprocess(
                image, mask, canvas_size=768
            )
        else:
            valid_mask = Image.new("L", image.size, 1)

            metadata = {
                "original_size": (original_h, original_w),
                "resized_size": (original_h, original_w),
                "scale_x": 1.0,
                "scale_y": 1.0,
                "padding": (0, 0, 0, 0),
            }

        # Apply augmentation (training only)
        if self.transform is not None:
            image_array = np.asarray(image)
            mask_array = np.asarray(mask)
            valid_array = np.asarray(valid_mask)

            augmented = self.transform(
                image=image_array,
                mask=mask_array,
                valid_mask=valid_array,
            )

            image = Image.fromarray(augmented["image"])
            # Albumentations returns each target under its own key.  Indexing
            # ``mask`` here would select rows from a 2-D mask, collapsing it
            # to one dimension and discarding the lesion annotations.
            mask = Image.fromarray(augmented["mask"])
            valid_mask = Image.fromarray(augmented["valid_mask"])

            metadata["spatially_augmented"] = True

        # Image: [H, W, 3] -> [3, H, W]
        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        # Binary mask: [H, W] -> [1, H, W]
        mask_tensor = _binary_mask_tensor(mask)

        # Valid mask
        valid_array = (
            np.asarray(valid_mask, dtype=np.float32)
        )
        valid_tensor = torch.from_numpy(
            valid_array[None, ...].copy()
        )

        result = {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "image_id": sample["image_id"],
            "metadata": metadata,
        }
        if original_mask is not None:
            result["original_mask"] = original_mask
        return result

class PatchDataset(Dataset):
    """Load original-resolution patches for the patch U-Net

    balanced: sample MA-positive and negative patches for training.
    grid: use all candidate patches without ground-truth sampling.
    """

    def __init__(
        self,
        dataset: str = "ddr",
        split: str = "train",
        patch_size: int = 128,
        stride: int = 128,
        sampling: str = "balanced",
        patches_per_image: int = 32,
        positive_fraction: float = 0.5,
        min_retina_coverage: float = DEFAULT_MIN_RETINA_COVERAGE,
        seed: int = 42,
        root: str | Path = PROJECT_ROOT,
        transform=None,
        cache: bool = True,
        patch_cache: bool = False,
        preprocessing: str = "baseline",
        paper_canvas_size: int = 768,
    ):
        if dataset not in DATASET_SPLITS:
            raise ValueError(f"Unknown dataset: {dataset}")

        if split not in DATASET_SPLITS[dataset]:
            raise ValueError(f"Invalid split: {split}")

        if sampling not in {"balanced", "grid"}:
            raise ValueError("sampling must be 'balanced' or 'grid'")
        if preprocessing not in {"baseline", "paper"}:
            raise ValueError("preprocessing must be 'baseline' or 'paper'")
        if paper_canvas_size <= 0:
            raise ValueError("paper_canvas_size must be positive")

        if sampling == "balanced" and split != "train":
            raise ValueError(
                "Balanced ground-truth sampling is training-only"
            )

        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be positive")

        if patches_per_image < 0:
            raise ValueError("patches_per_image cannot be negative")

        if not 0 <= positive_fraction <= 1:
            raise ValueError(
                "positive_fraction must be between 0 and 1"
            )

        if not 0 <= min_retina_coverage <= 1:
            raise ValueError("min_retina_coverage must be between 0 and 1")

        if transform is not None and (
            dataset != "ddr"
            or split != "train"
            or sampling != "balanced"
        ):
            raise ValueError("Random patch augmentation is only allowed for DDR balanced training")

        self.root = Path(root)
        self.patch_size = patch_size
        self.sampling = sampling
        self.min_retina_coverage = min_retina_coverage
        self.transform = transform
        self.cache = cache
        self.patch_cache_enabled = patch_cache
        self.preprocessing = preprocessing
        self.paper_canvas_size = paper_canvas_size
        self._paper_prepared: dict[tuple[str, str], tuple[Image.Image, Image.Image]] = {}
        self.patch_disk_cache = (
            PatchDiskCache(
                self.root / "data" / "cache" / "patch_data"
            )
            if patch_cache and preprocessing == "baseline"
            else None
        )

        manifest = (
            self.root / "data" / "splits" /
            dataset / f"{split}.csv"
        )

        samples = _read_manifest(manifest)
        _validate_split_isolation(self.root, dataset, split, samples)
        use_cache = self.cache and self.min_retina_coverage > 0

        image_info = []
        grids = {}
        for sample in samples:
            image_path = self.root / sample["image_path"]
            mask_path = self.root / sample["mask_path"]
            with Image.open(image_path) as image:
                image_size = image.size
            with Image.open(mask_path) as mask:
                if image_size != mask.size:
                    raise ValueError(
                        f"Image-mask mismatch: {sample['image_id']}"
                    )
            height, width = (paper_canvas_size, paper_canvas_size) if preprocessing == "paper" else (image_size[1], image_size[0])
            grid = generate_patch_coordinates(
                image_size=(height, width), patch_size=patch_size, stride=stride
            )
            grids[sample["image_id"]] = set(grid)
            image_info.append((sample, image_path, mask_path, grid))

        parameters = None
        cache_path = None
        cached_coordinates = None
        if use_cache:
            image_fingerprints = []
            for _, image_path, _, _ in image_info:
                stat = image_path.resolve().stat()
                image_fingerprints.append({
                    "path": str(image_path.resolve()),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                })
            parameters = {
                "dataset": dataset,
                "split": split,
                "manifest_hash": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "image_fingerprints": image_fingerprints,
                "patch_size": patch_size,
                "stride": stride,
                "min_retina_coverage": min_retina_coverage,
                "intensity_threshold": 13,
                "fov_algorithm_version": 1,
                "preprocessing": preprocessing,
                "paper_canvas_size": paper_canvas_size,
            }
            cache_key = make_cache_key(parameters)
            cache_path = (
                self.root / "data" / "cache" / "patch_indices"
                / f"{dataset}_{split}_{cache_key}.json"
            )
            payload = load_cache(cache_path, parameters, return_payload=True)
            if payload is not None and _valid_cached_coordinates(
                payload["coordinates"], grids
            ):
                cached_coordinates = payload["coordinates"]
                print(f"FOV cache hit: {cache_path.name}")
            else:
                print("FOV cache miss: computing coordinates")

        if cached_coordinates is None:
            eligible_coordinates = {}
            for sample, image_path, mask_path, grid in image_info:
                coordinates = grid
                if self.min_retina_coverage > 0:
                    with Image.open(image_path) as image, Image.open(mask_path) as mask:
                        if preprocessing == "paper":
                            prepared, _, fov, _ = paper_preprocess(image.convert("RGB"), mask.copy(), paper_canvas_size)
                            rgb_array = np.asarray(prepared)
                            # Use the paper's separately generated FOV, rather
                            # than estimating one from the enhanced image.
                            coordinates = [c for c in coordinates if np.asarray(fov)[c[1]:c[1]+patch_size, c[0]:c[0]+patch_size].mean() >= min_retina_coverage]
                        else:
                            rgb_array = np.asarray(image.convert("RGB"))
                            coordinates = filter_fov_coordinates(rgb_array, coordinates, patch_size, self.min_retina_coverage)
                eligible_coordinates[sample["image_id"]] = coordinates
            if use_cache and cache_path is not None and parameters is not None:
                serialized = {
                    image_id: [[x, y] for x, y in coordinates]
                    for image_id, coordinates in eligible_coordinates.items()
                }
                save_cache(cache_path, serialized, parameters)
                print(f"FOV cache saved: {cache_path.name}")
        else:
            eligible_coordinates = {
                image_id: [tuple(xy) for xy in coordinates]
                for image_id, coordinates in cached_coordinates.items()
            }

        self.patches = []
        for image_index, (sample, image_path, mask_path, _) in enumerate(image_info):
            coordinates = eligible_coordinates[sample["image_id"]]
            if sampling == "balanced":
                with Image.open(mask_path) as mask, Image.open(image_path) as image:
                    if preprocessing == "paper":
                        _, paper_mask, _, _ = paper_preprocess(image.convert("RGB"), mask.copy(), paper_canvas_size)
                        mask_array = (np.asarray(paper_mask) > 0).astype(np.float32)
                    else:
                        mask_array = (np.asarray(mask.copy()) > 0).astype(np.float32)
                coordinates = sample_training_coordinates(
                    torch.from_numpy(mask_array[None, ...]), coordinates,
                    patches_per_image, positive_fraction, patch_size,
                    seed + image_index,
                )
            for x, y in coordinates:
                self.patches.append({
                    "image_id": sample["image_id"], "image_path": image_path,
                    "mask_path": mask_path, "x": x, "y": y,
                })

        if not self.patches:
            raise ValueError(
                "No patches available after sampling/FOV filtering. "
                "Try lowering min_retina_coverage."
            )

    def __len__(self):
        return len(self.patches)
    
    def _load_raw_patch(self, patch):
        """Load an unaugmented RGB patch and binary MA mask."""
        image_path = patch["image_path"]
        mask_path = patch["mask_path"]

        x = int(patch["x"])
        y = int(patch["y"])
        size = self.patch_size

        cache_path = None

        if self.patch_disk_cache is not None:
            cache_path = self.patch_disk_cache.path_for(
                image_path,
                mask_path,
                x,
                y,
                size,
            )

            cached = self.patch_disk_cache.load(cache_path)

            if cached is not None:
                return cached

        # Cache miss or caching disabled.
        box = (x, y, x + size, y + size)

        # Some focused cache tests deliberately construct a minimal instance
        # with ``__new__``.  Treat such legacy/minimal instances as baseline.
        preprocessing = getattr(self, "preprocessing", "baseline")
        if preprocessing == "paper":
            key = (str(image_path), str(mask_path))
            prepared_cache = getattr(self, "_paper_prepared", None)
            if prepared_cache is None:
                prepared_cache = self._paper_prepared = {}
            if key not in prepared_cache:
                with Image.open(image_path) as img, Image.open(mask_path) as ann:
                    processed, processed_mask, _, _ = paper_preprocess(
                        img.convert("RGB"), ann.copy(),
                        getattr(self, "paper_canvas_size", 768),
                    )
                prepared_cache[key] = (processed, processed_mask)
            image, mask = prepared_cache[key]
        else:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            with Image.open(mask_path) as img:
                mask = img.copy()
        image_patch = np.asarray(image.crop(box))
        mask_patch = np.asarray(mask.crop(box))

        if mask_patch.ndim == 3:
            mask_patch = mask_patch[..., 0]

        # Store the binary mask, before augmentation.
        mask_patch = (mask_patch > 0).astype(np.uint8)
        image_patch = np.ascontiguousarray(image_patch)

        if cache_path is not None:
            self.patch_disk_cache.save(
                cache_path,
                image_patch,
                mask_patch,
            )

        return image_patch, mask_patch


    def __getitem__(self, index):
        entry = self.patches[index]

        x, y = entry["x"], entry["y"]
        box = (
            x,
            y,
            x + self.patch_size,
            y + self.patch_size,
        )

        # Load the unaugmented patch
        # Use disk cache when enabled, otherwise original files
        image_patch, mask_patch = self._load_raw_patch(entry)

        # Apply augmentation to the extracted patch
        if self.transform is not None:
            augmented = self.transform(
                image=np.asarray(image_patch),
                mask=np.asarray(mask_patch),
            )

            image_patch = Image.fromarray(augmented["image"])
            mask_patch = Image.fromarray(augmented["mask"])

        # Image: RGB [H, W, 3] -> [3, H, W].
        image_array = (
            np.asarray(image_patch, dtype=np.float32) / 255.0
        )
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        # Mask: binary [H, W] -> [1, H, W].
        mask_array = (
            np.asarray(mask_patch) > 0
        ).astype(np.float32)

        mask_tensor = torch.from_numpy(
            mask_array[None, ...]
        )

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_id": entry["image_id"],
            "coordinate": torch.tensor([x, y], dtype=torch.long),
        }

    def prepare_patch_cache(self):
        """Pre-extract patches while decoding each source image once."""
        if self.patch_disk_cache is None:
            raise RuntimeError(
                "Initialize PatchDataset with patch_cache=True."
            )

        grouped = defaultdict(list)

        for patch in self.patches:
            key = (
                str(patch["image_path"]),
                str(patch["mask_path"]),
            )
            grouped[key].append(patch)

        written = 0
        existing = 0

        for (image_path, mask_path), patches in grouped.items():
            missing = []

            for patch in patches:
                path = self.patch_disk_cache.path_for(
                    image_path,
                    mask_path,
                    patch["x"],
                    patch["y"],
                    self.patch_size,
                )

                if self.patch_disk_cache.load(path) is None:
                    missing.append((patch, path))
                else:
                    existing += 1

            if not missing:
                continue

            # Decode each image and mask only once.
            with Image.open(image_path) as img:
                image = img.convert("RGB")

            with Image.open(mask_path) as img:
                mask = img.copy()

            for patch, path in missing:
                x, y = int(patch["x"]), int(patch["y"])
                size = self.patch_size
                box = (x, y, x + size, y + size)

                image_patch = np.asarray(image.crop(box))
                mask_patch = np.asarray(mask.crop(box))

                if mask_patch.ndim == 3:
                    mask_patch = mask_patch[..., 0]

                mask_patch = (
                    mask_patch > 0
                ).astype(np.uint8)

                self.patch_disk_cache.save(
                    path,
                    np.ascontiguousarray(image_patch),
                    mask_patch,
                )

                written += 1

        print(f"Patch cache: {written} created, {existing} already present")

