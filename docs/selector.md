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
sidecar JSON records the manifest hash and checkpoint hashes. The progress bar
shows completed images and ETA; its status also reports the current fold,
image, and patch-inference or lesion-labeling progress. Completed image results
are saved in an adjacent `.parts` directory so rerunning the same command can
resume after interruption. Resume is allowed only when the manifest, data split
files, checkpoints, and generation settings match. Existing output files are
not overwritten. Coarse features are calculated in batches on the selected
device. Benefit maps are validated and transferred once per image; connected
components use labels without computing unused region statistics. Exact
per-patch lesion matching remains on the CPU to preserve the established
benefit definition.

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
The trainer keeps the compact feature and target arrays on the selected
device for minibatch updates, displays batch progress with epoch loss
summaries, and atomically saves `best.pt` when validation improves plus a
resumable `last.pt` after every completed epoch. The last checkpoint includes
optimizer, history, and random-number-generator state; resume only with the
same dataset and training settings.

Run:

```powershell
python -m src.training.train_selector `
  --data PATH\TO\benefits.npz `
  --output-dir outputs\selector `
  --device cuda
```

Continue an interrupted run from its latest complete epoch:

```powershell
python -m src.training.train_selector `
  --data PATH\TO\benefits.npz `
  --output-dir outputs\selector `
  --device cuda `
  --resume outputs\selector\last.pt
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

## AIStation OOF workflow

The fixed-checkpoint helper `scripts/generate_fixed_selector_targets.py`
produces a development smoke dataset from DDR validation. It is not strict
OOF data: the available checkpoints were selected using DDR validation. The
one-image smoke output `outputs/selector/fixed_valid.npz` is only a software
test and has no separate MLP training image group. Do not train or report the
MLP from that one-image artifact.

> **Historical smoke path only.** This helper and the later example that uses
> 50/100/200 budgets are retained for research provenance. They are superseded
> for final reporting by [the frozen test protocol](frozen_test_protocol.md)
> (K=5/10/25); they must
> not be used to tune or reproduce the frozen final evaluation.

For the research workflow, run these steps on AIStation with CUDA, the
complete repository, raw DDR data, and the dependencies installed. Use a
persistent plan directory **beside** the repository, not inside it; the plan
contains six Git worktrees and model checkpoints.

1. Prepare five OOF folds plus an image-disjoint selector-validation group:

   ```bash
   python scripts/prepare_oof_folds.py \
     --root "$PWD" \
     --output-dir "$HOME/selector_oof_plan" \
     --folds 5 \
     --seed 42
   ```

   The command prints the selector train/validation image counts and the six
   worktree names. It does not train models.

2. Train both segmentation models for all folds:

   ```bash
   python scripts/train_selector_oof_models.py \
     --plan-dir "$HOME/selector_oof_plan"
   ```

   This trains one coarse and one Patch U-Net in each fold worktree. It uses
   the existing model-training entry points and the fixed DDR validation split
   for checkpoint selection; those validation images are excluded from all
   target-image folds. Each log is saved under
   `$HOME/selector_oof_plan/logs/`. The command resumes from saved latest
   checkpoints and preserves completed best checkpoints.

   To run one fold at a time (useful for quotas or disconnected sessions):

   ```bash
   python scripts/train_selector_oof_models.py \
     --plan-dir "$HOME/selector_oof_plan" \
     --fold fold-0
   ```

   Repeat for `fold-1`, `fold-2`, `fold-3`, `fold-4`, and
   `selector-validation`.

3. Generate OOF benefit labels:

   ```bash
   python scripts/generate_selector_targets.py \
     --root "$PWD" \
     --fold-manifest "$HOME/selector_oof_plan/oof_folds.json" \
     --output "$HOME/selector_oof_plan/benefits_ddr_train.npz" \
     --device cuda \
     --patch-batch-size 8
   ```

4. Train the selector:

   ```bash
   python -m src.training.train_selector \
     --data "$HOME/selector_oof_plan/benefits_ddr_train.npz" \
     --output-dir "$HOME/selector_oof_plan/selector_model" \
     --device cuda
   ```

5. Download the plan manifest, generated NPZ and JSON sidecar, selector
   checkpoint, training history, and model-fold logs to the local project.
   Keep DDR test and IDRiD untouched until the evaluation stage.

This OOF workflow requires training 12 segmentation runs (six folds times two
models), so it may take substantial GPU time. It is the leakage-safe route;
the DDR-validation fixed-checkpoint path is a faster development-only
alternative and must be reported separately.

## Evaluate the trained selector on DDR test

On AIStation, from the repository root and in the training Python environment:

```bash
PLAN=/PATH/TO/memberD_oof_20261202_corrected
PY=/PATH/TO/dda4220/bin/python
"$PY" -c 'import numpy as np, torch; print(torch.from_numpy(np.zeros(1, dtype=np.float32))); assert torch.cuda.is_available()'
"$PY" -m scripts.evaluate_selector \
  --coarse-checkpoint "$PLAN/runs/coarse/selector-validation/best_dice.pt" \
  --patch-checkpoint "$PLAN/runs/patch/selector-validation/best.pt" \
  --selector-checkpoint "$PLAN/selector_model/best.pt" \
  --dataset ddr --device cuda --budgets 50 100 200 --seed 42 --threshold 0.5 \
  --output "$PLAN/ddr_test_selector_comparison.csv"
```

Run the conversion and CUDA check before launching evaluation. AIStation's
system Python previously loaded a NumPy build incompatible with its PyTorch.
The explicit interpreter above is the one used for OOF target generation.

Each selector runs the full inference pipeline with the same checkpoints, grid,
budget, and probability threshold. The random baseline uses one reproducible
seed per image. The CSV reports pooled Dice and lesion sensitivity, false
positives per image, actual mean patch count, and synchronized mean inference
time per image. Timing excludes dataset loading and metric calculation.
The progress bar shows completed images, the active selector and budget, and
the estimated time remaining. The runner saves accumulated results atomically
after each completed image in `ddr_test_selector_comparison.csv.progress.json`.
To resume after an interruption, rerun the same command with the same output
path. Only the image in progress needs to be repeated. The final CSV is written
after all images are complete.

After reviewing the DDR test run, use the same command with `--dataset idrid`
and `--output "$PLAN/idrid_test_selector_comparison.csv"`. Keep the same
checkpoints, budgets, and threshold for external evaluation.

## Expanded coarse-only schemas

`src/selection/expanded_features.py` defines the ordered `v4a` (10), `v4b`
(22), and `v4c` (24) schemas.  `scripts/regenerate_oof_features.py` preserves
the frozen seven OOF columns and labels, appending only the 17 V4 additions.
`scripts/train_selector_variants.py` records the ordered schema in each
checkpoint; production and cached selection reject mismatched schemas.

For OOF-vs-frozen-cache shift diagnostics, run
`scripts/diagnose_selector_distribution_shift.py`. It writes resumable,
per-image candidate shards, calculates standalone benefits once per cached
candidate, and reuses V4c extraction for the ordered V4a/V4b prefixes.
