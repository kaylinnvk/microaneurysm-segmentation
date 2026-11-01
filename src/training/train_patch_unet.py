"""Train the high-resolution patch U-Net on DDR."""

from torch.utils.data import DataLoader

from src.data_processing.datasets import PatchDataset


def main():
    # 1. Prepare training data
    train_dataset = PatchDataset(
        dataset="ddr",
        split="train",
        sampling="balanced",
        patch_size=256,
        stride=128,
        patches_per_image=32,
        positive_fraction=0.5,
        seed=42,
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
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    # 3. TODO: Initialize patch U-Net

    # 4. TODO: Define loss function and optimizer

    # 5. TODO: Implement training loop

    # 6. TODO: Implement validation loop

    # 7. TODO: Save best model checkpoint


if __name__ == "__main__":
    main()