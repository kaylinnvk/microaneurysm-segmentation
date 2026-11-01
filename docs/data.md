# Data guide

## Datasets and splits

We use **DDR** for development and hold **IDRiD** out for external evaluation. Keep official splits; do not randomly redistribute images or patches across splits.

| Dataset | Train | Validation | Test | Use |
|---|---:|---:|---:|---|
| DDR | 383 | 149 | 225 | Train, tune, final internal evaluation |
| IDRiD | 54 | — | 27 | External evaluation only (report official subsets separately if evaluating all 81) |

The local dataset validation found 757 DDR images and 81 IDRiD images with matching masks and no read, alignment, or encoding errors. DDR's train/validation/test MA masks include 69/17/101 empty masks. Empty means *no annotated positive pixels*, not a missing file.

## Local file layout

```text
data/
  raw/
    ddr/
      images/{train,valid,test}/
      masks/{train,valid,test}/microaneurysms/
    idrid/
      images/{train,test}/
      masks/{train,test}/microaneurysms/
  splits/
    ddr/{train,valid,test}.csv
    idrid/{train,test}.csv
  processed/
```

`data/raw/` and `data/processed/` are Git-ignored; do not commit images or masks. The tracked manifests in `data/splits/` contain repository-relative paths (`image_id`, `image_path`, `mask_path`, `has_mask`). Each teammate downloads or copies datasets into the same layout.

## Setup and validation

From the repository root, with the project virtual environment active:

```bash
python -m pip install -e ".[dev]"
python scripts/generate_splits.py
python -m src.data_processing.validation
python -m pytest tests/ -v
```

Only regenerate manifests when the local folder contents or pairing rules change; review diffs before committing. PyTorch installation may need a machine-specific CPU/CUDA build.

## Loading images for the coarse U-Net

```python
from torch.utils.data import DataLoader
from src.data_processing.datasets import RetinalDataset

train_ds = RetinalDataset("ddr", "train", mode="coarse", image_size=(1024, 1024))
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
batch = next(iter(train_loader))

# batch["image"]:      [B, 3, 1024, 1024], float32 in [0,1]
# batch["mask"]:       [B, 1, 1024, 1024], binary float32
# batch["valid_mask"]: [B, 1, 1024, 1024], 1 for real image, 0 for padding
```

Preprocessing preserves aspect ratio, resizes, then pads to 1024×1024. Image interpolation is bilinear; mask interpolation is nearest-neighbor. The valid mask excludes **added padding**, not the dark background inside an actual fundus photo. Use `batch["valid_mask"]` when computing pixelwise training loss.

## Loading original images and training patches

```python
from src.data_processing.datasets import RetinalDataset, PatchDataset

full_image_ds = RetinalDataset("ddr", "train", mode="original")
patch_ds = PatchDataset(
    dataset="ddr", split="train", sampling="balanced",
    patch_size=256, stride=128, patches_per_image=32,
    positive_fraction=0.5, seed=42,
)
patch = patch_ds[0]
# patch["image"]: [3,256,256]
# patch["mask"]:  [1,256,256]
# patch["coordinate"]: tensor([x,y]) in original-image pixels
```

`PatchDataset(sampling="balanced")` uses **training annotations** to provide positive and negative patches; it is for patch U-Net training, **not** inference patch selection. `sampling="grid"` provides a fixed candidate grid for validation or inspection. Original images may have different sizes; ordinary DataLoader batching of full-size images generally needs batch size 1 or a custom collate function.

## Mask encoding and leakage precautions

- DDR raw MA masks have values 0/255; IDRiD raw MA masks have values 0/1. Dataset loaders return binary float32 masks using `mask > 0`.
- Never use DDR test or IDRiD to train or tune models, candidate settings, or decision thresholds.
- Keep all patches from an original image in that image's designated split.
- Preserve original-resolution masks for final evaluation.
