# Module interfaces

## Overview

```mermaid
flowchart TD
    A[Original retinal image] --> B[Resize + pad]
    B --> C[Coarse U-Net logits]
    C --> D[Sigmoid + restore to original resolution]
    D --> E[Shared patch candidate grid]
    E --> F[Selector ranks candidates; choose top K]
    A --> G[Crop selected 256x256 original-resolution patches]
    F --> G
    G --> H[Patch U-Net logits]
    H --> I[Sigmoid + merge into coarse map]
    D --> I
    I --> J[Full-resolution probability map]
```

**Model training vs inference:** During training, the patch U-Net can sample annotated positive patches from DDR train. During inference, the selector chooses patches **without ground-truth masks**.

## Tensor and coordinate conventions

| Item | Convention |
|---|---|
| Coarse input | `[B,3,1024,1024]` RGB float32 `[0,1]` |
| Coarse output | `[B,1,1024,1024]` **logits** |
| Patch input | `[B,3,256,256]` RGB float32 `[0,1]` |
| Patch output | `[B,1,256,256]` **logits** |
| Ground-truth mask | `[B,1,H,W]` binary float32 |
| Candidate coordinates | `(x,y)` **top-left**, integer **original-image** pixels |
| Image size metadata | `(height,width)` |
| Patch sizes/stride | 256, 128 (current baseline; configurable) |
| Selector result | List of up to K distinct coordinates drawn from shared candidates |

**Important:** PyTorch tensor slicing is `tensor[..., y:y+P, x:x+P]` despite coordinates being `(x,y)`.

## Data and preprocessing

- `src/data_processing/datasets.py`: `RetinalDataset(dataset, split, mode, image_size, transform=None)` and `PatchDataset(dataset, split, sampling, patch_size, stride, min_retina_coverage=0.0, transform=None, cache=True, patch_cache=False, ...)`.
- `src/data_processing/preprocessing.py`: `resize_and_pad(image, mask, target_size)` → `(image, mask, valid_mask, metadata)`.
- `metadata` fields: `original_size`, `resized_size`, `scale_x`, `scale_y`, `padding=(top,left,bottom,right)`.
- `src/data_processing/patches.py`: `generate_patch_coordinates((H,W), patch_size, stride)`, `filter_fov_coordinates(image, coordinates, patch_size, min_coverage)`, `extract_patch(tensor,(x,y),patch_size)`, `sample_training_coordinates(...)`.

`min_retina_coverage` filters RGB-derived FOV candidates before balanced
sampling. The coordinate cache (`cache=True`) stores those eligible candidates;
the patch cache (`patch_cache=True`) stores unaugmented cropped image/mask
arrays. They are independent local caches under `data/cache/`. Both caches
invalidate on relevant source-file changes and recover from malformed entries.
Augmentation is DDR-training-only; spatially augmented coarse metadata cannot
be passed to `restore_probability_map`.

## Coordinate mapping and merging

```python
import torch
from src.data_processing.coordinates import restore_probability_map
from src.data_processing.patches import generate_patch_coordinates
from src.evaluation.merging import merge_patch_predictions

# Example for a single image (without DataLoader batch collation of metadata):
coarse_probs = torch.sigmoid(coarse_logits)[0]  # [1,1024,1024]
original_probs = restore_probability_map(coarse_probs, coarse_sample["metadata"])
coords = generate_patch_coordinates(original_sample["image"].shape[-2:], 256, 128)

# After selector and patch model prediction:
# selected = [(x0,y0), ...]
# patch_probs = torch.sigmoid(patch_logits)  # [N,1,256,256]
# final_probs = merge_patch_predictions(original_probs, patch_probs, selected)
```

- `original_to_coarse`, `coarse_to_original`, and `original_box_to_coarse` use recorded resizing/padding metadata.
- `restore_probability_map` removes padding and bilinearly upsamples **probabilities** (not hard masks) to the original image size.
- `merge_patch_predictions` averages probabilities in overlapping selected patches and keeps the coarse probability elsewhere. Threshold only after merging.
- Coarse and original samples must have the **same image ID**.

## Selector and pipeline API

`src/selection/strategies.py` provides `select_random`, `select_probability`, `select_uncertainty` with call signature:

```python
selected = selector(original_coarse_probs, coordinates, patch_size, budget)
# selected: distinct [(x,y), ...], all from coordinates
```

The learned MLP selector should implement the same callable interface (or use an adapter). Inputs for selection are coarse predictions/image-derived features, never ground-truth masks during evaluation. The current inference pipeline is `src/pipeline.py:run_pipeline(...)` and accepts a selector callable. Model logits are converted with `torch.sigmoid()` inside the pipeline.

## Teammate handoff

| Owner | Primary code | Input from data pipeline |
|---|---|---|
| Coarse U-Net | `src/training/train_coarse_unet.py` | `RetinalDataset(..., mode="coarse")`, including `valid_mask` |
| Patch U-Net | `src/training/train_patch_unet.py` | `PatchDataset(..., sampling="balanced")` |
| Selector | `src/selection/` | Shared candidate grid and original-resolution coarse probabilities |
| Integration | `src/pipeline.py`, `src/evaluation/merging.py` | Both models, selector, coordinates, checkpoint loading |

Training templates are starters, not complete training implementations. Checkpoint paths and model architectures must be coordinated with the relevant teammate.

## Patch U-Net baseline

`src.models.patch_unet.PatchUNet` accepts `[B,3,256,256]` RGB float tensors in
`[0,1]` and returns `[B,1,256,256]` logits. The default widths are
`(16,32,64,128)` with GroupNorm (up to 8 groups); both can be changed in the
constructor. `WeightedBCEDiceLoss` combines positive-weighted BCE-with-logits
and soft Dice. Empty target/prediction pairs have zero Dice loss; an optional
valid mask excludes pixels from both terms.

Train on DDR train and validate on DDR valid (the script never opens test or
IDRiD):

```bash
python -m src.training.train_patch_unet --epochs 50 --batch-size 8 \
  --learning-rate 0.0001 --full-validation-every 4
```

The sampler remains Member A's `PatchDataset(sampling="balanced")` with no
augmentation by default. `latest.pt` is resumable with `--resume`; `best.pt`
is selected by pooled full-image Dice at `--threshold`, using exhaustive
256/128 patches and shared overlap averaging. Each checkpoint stores model and
optimizer state, epoch, architecture/configuration and latest metrics. Full
image validation reports pooled Dice/IoU, precision, sensitivity, 8-connected
lesion sensitivity with maximum-cardinality overlap matching, false positives
per image, and the count on empty images. Patch validation loss is diagnostic
only and does not select checkpoints.

`src.inference.patch_inference.predict_patches(model, patches, coordinates,
batch_size=16, device=None)` accepts `[N,3,P,P]`, preserves input order, and
returns CPU probabilities `[N,1,P,P]` plus matching integer `(x,y)` top-left
coordinates. `reconstruct_probability_map(model, image, patch_size=256,
stride=128, batch_size=16, return_patches=False)` accepts `[3,H,W]` and
returns `[1,H,W]` probabilities. With `return_patches=True`, it returns a
mapping containing the merged map, individual patch probabilities, and their
coordinates. Coordinates are original-resolution pixels; tensor indexing is
`[..., y:y+P, x:x+P]`.

`src.evaluation.benchmark.benchmark_inference` reports mean, p50, p95, and
patches/second for model-only latency per patch and per batch, plus complete
full-image extraction, inference, and merging time, with warmup and CUDA
synchronization. Model-only timing excludes tensor transfer.
