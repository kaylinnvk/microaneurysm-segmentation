import albumentations as A

def get_augmentation(
    split: str,
    geometric: bool = True,
    photometric: bool = True,
):
    # Never randomly augment validation/test data
    if split != "train":
        return A.Compose([])

    transforms = []

    if geometric:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5)
        ])

    if photometric:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_range=(-0.10, 0.10),
                contrast_range=(-0.10, 0.10),
                p=0.4,
            )
        )

    return A.Compose(
        transforms,
        additional_targets={"valid_mask": "mask"},
    )