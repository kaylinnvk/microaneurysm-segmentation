# Learned benefit-aware patch selector

## Overview

The Member D selector predicts how much high-resolution refinement will
benefit each original-resolution candidate patch. It uses only coarse
probability-map statistics during inference.

Candidate patches come from the shared grid in
`src/data_processing/patches.py`. The current default is 256-pixel patches
with a 128-pixel stride. Candidate coordinates use top-left `(x,y)` pixels,
and the grid also includes patches with low coarse-lesion probability.

## Coarse probability features

For each candidate region, `src/selection/features.py` extracts:

1. Maximum probability
2. Mean probability
3. Probability standard deviation
4. 90th percentile
5. Fraction above the configured probability threshold
6. Mean binary entropy
7. Maximum binary entropy

Binary entropy is:

\[
H(p)=-p\log(p)-(1-p)\log(1-p)
\]

Probabilities are clipped only inside this calculation. All feature names
and their ordering are fixed in `FEATURE_NAMES`.

## Benefit labels

Lesion counts use 8-connected components and maximum-cardinality one-to-one
matching of predicted and annotated components connected by any shared
foreground pixel. This matches `src/evaluation/metrics.py`.

For a patch, the benefit score is:

\[
B=(TP_{\mathrm{refined}}-TP_{\mathrm{coarse}})
-\lambda_{FP}(FP_{\mathrm{refined}}-FP_{\mathrm{coarse}})
\]

`lambda_fp` is configurable. A positive benefit rewards recovered lesions;
additional false-positive lesions reduce the score.

Benefit generation must compare coarse and refined predictions over exactly
the same ground-truth patch region. Overlapping patches receive separate
patch-level labels and are never used to count the same lesion twice in a
global image metric.

### Leakage policy

Training benefit targets must use DDR development data and out-of-fold
predictions from segmentation models. For each target image, neither the
coarse nor Patch U-Net used to generate its prediction may have been trained
on that image or used it for checkpoint/epoch selection.

DDR test annotations and all IDRiD annotations are evaluation-only. They
must not train the MLP, select hyperparameters, or tune thresholds.

`scripts/generate_selector_targets.py` enforces image-level exclusion using
the fold manifest's declared training and checkpoint-selection image IDs.
Those declarations must come from trusted training records; the script cannot
independently prove how an externally supplied checkpoint was trained.

The fold manifest also assigns target images to selector train and validation
sets. All patches from an image stay together, avoiding image-level leakage
between those two sets.

Example manifest structure:

```json
{
  "selector_train_image_ids": ["ddr-id-001"],
  "selector_valid_image_ids": ["ddr-id-002"],
  "folds": [
    {
      "name": "fold-0",
      "image_ids": ["ddr-id-001", "ddr-id-002"],
      "coarse_checkpoint": "fold-0/coarse.pt",
      "patch_checkpoint": "fold-0/patch.pt",
      "coarse_training_image_ids": ["ddr-id-003"],
      "coarse_selection_image_ids": [],
      "patch_training_image_ids": ["ddr-id-004"],
      "patch_selection_image_ids": []
    }
  ]
}
```

In a real manifest, every DDR train image used as a target must appear
exactly once in the fold assignments, and each target ID must be absent from
both model training and checkpoint-selection IDs for its assigned fold.
The example IDs above are placeholders, not actual project data.

Generate the reusable target file:

```powershell
python scripts/generate_selector_targets.py `
  --fold-manifest PATH\TO\oof_folds.json `
  --output outputs\selector\benefits_ddr_train.npz `
  --device auto `
  --patch-batch-size 8
```

This writes an NPZ containing features, benefit labels, image-level train and
validation masks, image IDs, coordinates, fold IDs, and feature names. A
sidecar JSON records the manifest hash and checkpoint hashes. Existing output
files are not overwritten.

## MLP training

`src/models/selector.py` contains a compact fully connected benefit MLP.
The standard MSE loss is used for continuous targets.

Training data can be stored in NPZ format:

```text
features: [N,7] float32
benefits: [N] float32
train: [N] boolean
valid: [N] boolean
```

The standardizer is fit using training rows only. It is saved beside the
model checkpoint so inference uses exactly the same feature scaling.

Run:

```powershell
python -m src.training.train_selector \
  --data PATH\TO\benefits.npz \
  --output-dir outputs\selector
```

The checkpoint includes:

- MLP weights
- MLP configuration
- Feature names
- Feature mean and scale
- Training configuration
- Train/validation loss history

Real benefit labels and checkpoints are ignored by Git and must be shared
through the team's agreed storage mechanism.

## Baselines and integration

The existing baseline methods are in `src/selection/strategies.py`:

- Random selection
- Highest maximum coarse probability
- Highest mean coarse binary entropy
- Learned predicted-benefit top-K selection

All strategies accept the same candidate coordinates, patch size, and budget.
The learned selector is callable by `src/pipeline.py:run_pipeline`.

Example:

```python
from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector

model, scaler, metadata = load_selector_checkpoint(
    "outputs/selector/best.pt"
)
selector = LearnedBenefitSelector(
    model,
    scaler,
    feature_names=metadata["feature_names"],
)
```

## Current status

Implemented and tested:

- Coarse regional feature extraction
- Binary entropy
- Lesion-level benefit calculation
- MLP and feature standardizer
- Checkpoint save/load
- Learned top-K selection
- MLP reproducible CPU training

Pending real project data:

- Raw DDR/IDRiD data
- Coarse and Patch U-Net out-of-fold checkpoints plus trusted provenance
- Generated out-of-fold benefit labels
- Actual trained MLP checkpoint
- DDR test and IDRiD generalization experiments

No synthetic test data is treated as evidence of segmentation performance.
