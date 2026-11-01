"""Train the coarse U-Net on resized DDR retinal images.

Run from repository root:
    python -m src.training.train_coarse_unet
"""

from torch.utils.data import DataLoader

from src.data_processing.datasets import RetinalDataset


def main():
    # 1. Prepare training data
    train_dataset = RetinalDataset(
        dataset="ddr",
        split="train",
        mode="coarse",
        image_size=(1024, 1024),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
    )

    # 2. Prepare validation data
    valid_dataset = RetinalDataset(
        dataset="ddr",
        split="valid",
        mode="coarse",
        image_size=(1024, 1024),
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    # 3. TODO: Initialize coarse U-Net

    # 4. TODO: Define loss function and optimizer
    # Use batch["valid_mask"] to exclude padding from the loss.

    # 5. TODO: Implement training loop

    # 6. TODO: Implement validation loop

    # 7. TODO: Save best model checkpoint


if __name__ == "__main__":
    main()
