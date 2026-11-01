"""PyTorch dataset loader for DDR and IDRiD microaneurysm segmentation."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data_processing.preprocessing import resize_and_pad


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_SPLITS = {
    "ddr": {"train", "valid", "test"},
    "idrid": {"train", "test"},
}


class RetinalDataset(Dataset):
    """Load retinal images and binary microaneurysm masks."""

    def __init__(
        self,
        dataset: str,
        split: str,
        mode: str = "coarse",
        image_size: tuple[int, int] = (1024, 1024),
        root: str | Path = PROJECT_ROOT,
    ):
        if dataset not in DATASET_SPLITS:
            raise ValueError(f"Unknown dataset: {dataset}")

        if split not in DATASET_SPLITS[dataset]:
            raise ValueError(f"Invalid split '{split}' for {dataset}")

        if mode not in {"coarse", "original"}:
            raise ValueError("mode must be 'coarse' or 'original'")

        if len(image_size) != 2 or any(
            not isinstance(s, int) or s <= 0
            for s in image_size
        ):
            raise ValueError(
                "image_size must contain two positive integers"
            )

        self.dataset = dataset
        self.split = split
        self.mode = mode
        self.image_size = image_size
        self.root = Path(root)

        manifest = (
            self.root / "data" / "splits" / dataset / f"{split}.csv"
        )

        with manifest.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required = {"image_id", "image_path", "mask_path"}

            if not required.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Missing required columns in {manifest}"
                )

            self.samples = list(reader)

        if not self.samples:
            raise ValueError(f"No samples found in {manifest}")

        for sample in self.samples:
            if not sample["mask_path"]:
                raise ValueError(
                    f"Missing mask for {sample['image_id']}"
                )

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

        if self.mode == "coarse":
            image, mask, valid_mask, metadata = resize_and_pad(
                image,
                mask,
                target_size=self.image_size,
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

        # Image: [H, W, 3] -> [3, H, W]
        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        # Binary mask: [H, W] -> [1, H, W]
        mask_array = (
            np.asarray(mask) > 0
        ).astype(np.float32)
        mask_tensor = torch.from_numpy(
            mask_array[None, ...]
        )

        # Valid mask
        valid_array = (
            np.asarray(valid_mask, dtype=np.float32)
        )
        valid_tensor = torch.from_numpy(
            valid_array[None, ...].copy()
        )

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "image_id": sample["image_id"],
            "metadata": metadata,
        }
