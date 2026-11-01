from src.data_processing.datasets import PatchDataset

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

print("Total training patches:", len(train_dataset))

sample = train_dataset[0]

print("Image:", sample["image"].shape)
print("Mask:", sample["mask"].shape)
print("Image ID:", sample["image_id"])
print("Coordinates:", sample["coordinate"])