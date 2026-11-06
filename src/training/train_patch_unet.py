"""Train the high-resolution patch U-Net on DDR."""

import argparse

from torch.utils.data import DataLoader

from src.data_processing.augmentation import get_augmentation
from src.data_processing.datasets import PatchDataset


def main(
    augmentation: str = "none",
    min_retina_coverage: float = 0.05
):
    transform = None if augmentation == "none" else get_augmentation(
        "train", geometric=True, photometric=augmentation == "all"
    )

    print(f"Training augmentation: {augmentation}")
    print(f"Minimum retinal coverage: {min_retina_coverage:.0%}")

    # 1. Prepare training data
    train_dataset = PatchDataset(
        dataset="ddr",
        split="train",
        sampling="balanced",
        patch_size=256,
        stride=128,
        patches_per_image=32,
        positive_fraction=0.5,
        min_retina_coverage=min_retina_coverage,
        seed=42,
        transform=transform,
        cache=True,
        patch_cache=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    # 2. Prepare validation data
    valid_dataset = PatchDataset(
        dataset="ddr",
        split="valid",
        sampling="grid",
        patch_size=256,
        stride=128,
        min_retina_coverage=min_retina_coverage,
        transform=None,
        cache=True,
        patch_cache=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    print(f"Training patches: {len(train_dataset)}")
    print(f"Validation patches: {len(valid_dataset)}")

    # 3. TODO: Initialize patch U-Net

    # 4. TODO: Define loss function and optimizer

    # 5. TODO: Implement training loop

    # 6. TODO: Implement validation loop

    # 7. TODO: Save best model checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--augmentation", choices=("none", "geometric", "all"), default="none"
    )
    main(**vars(parser.parse_args()))
