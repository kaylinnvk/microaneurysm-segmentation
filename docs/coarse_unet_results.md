# Coarse U-Net baseline

## Methodology

We implemented a compact U-Net with four downsampling stages,
GroupNorm, bilinear upsampling, and a base width of 16 channels.
The model contains approximately 1.81 million parameters.

RGB retinal images were resized while preserving their aspect
ratio, then padded to 1024 × 1024. Input pixels were scaled to
[0,1]. The model produced one-channel logits, with sigmoid applied
outside the model.

Training used 383 DDR training images and 149 separate validation
images. The model was initialized from scratch.

| Setting | Value |
|---|---|
| Epochs | 50 |
| Batch size | 2 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss | Positive-weighted BCE + per-image soft Dice |
| Positive BCE weight | 100 |
| Data-loader workers | 2 |
| Random seed | 42 |
| Mixed precision | Enabled |
| Augmentation | None |
| GPU | NVIDIA TITAN RTX, 24 GB |

Padding was excluded from both loss terms using the validity mask.
The absence of augmentation differs from the proposal's planned
augmentation and is a limitation of this baseline.

## Training behaviour

Training loss decreased from 1.3050 to 0.4307 over 50 epochs.
Validation loss reached its minimum of 0.7628 at epoch 45.
Resized-resolution validation Dice reached its maximum of
0.4024 at epoch 31.

After approximately epoch 25, training loss continued decreasing
while validation improvement became less consistent. The widening
loss gap and plateau in validation Dice are consistent with
overfitting, although they do not establish its cause.

Peak allocated training GPU memory was approximately 3.22 GiB.
Training typically took about 24 seconds per epoch, excluding
validation and checkpoint saving.

Ten of 9,600 training updates were skipped because of non-finite
mixed-precision gradients. The model weights were not updated
for those batches.

## Checkpoint selection

| File | Selection rule | Epoch |
|---|---|---:|
| `best_dice.pt` | Highest resized validation Dice | 31 |
| `best.pt` | Lowest validation loss | 45 |
| `last.pt` | Latest completed epoch | 50 |

We selected `best_dice.pt` for the reported coarse baseline.
The final epoch was not automatically selected.

Experiment directory:

`outputs/coarse_train_20261115_164449_462440/`

## Original-resolution validation

Evaluation used the full original image without retinal FOV masking.
The separate FOV-restricted patch-model experiment changes the evaluated
region and is not the protocol used for these coarse results.
Comparisons should use matching image splits, evaluation regions,
threshold rules, and lesion-matching definitions.

Sigmoid probabilities were restored to each image's original
resolution before thresholding. All 149 DDR validation images
were evaluated without postprocessing.

| Threshold | Pooled pixel Dice | Lesion sensitivity | False positives/image |
|---|---:|---:|---:|
| 0.1 | 0.3800 | 0.4394 | 4.87 |
| 0.3 | 0.3953 | 0.3951 | 3.60 |
| 0.5 | 0.3969 | 0.3709 | 2.89 |
| 0.7 | 0.3725 | 0.3435 | 2.46 |
| 0.9 | 0.3185 | 0.3052 | 1.95 |

Lesions were defined as 8-connected foreground components.
Predicted and annotated components were matched using any-pixel
overlap and maximum-cardinality one-to-one matching.

A predicted pixel was foreground when its probability was greater
than or equal to the threshold. Lesion sensitivity was calculated
as matched annotated components divided by all annotated
components. False positives per image were unmatched predicted
components divided by the number of images.

Threshold 0.5 produced the highest pooled pixel Dice among the
thresholds evaluated. At this threshold:

- Pooled pixel Dice: 0.3969.
- Mean image Dice: 0.4127.
- Pixel precision: 0.4990.
- Pixel recall: 0.3295.
- Lesion sensitivity: 0.3709.
- False positives per image: 2.89.

Lower thresholds increased lesion sensitivity while introducing
more false detections. These thresholds were explored on
validation data; no final operating threshold has been established
using independent test data.

## Qualitative observations

Selected validation examples showed predictions near annotated
lesions, but predicted regions were often larger than the
ground-truth masks. Additional detections were also visible.

These examples illustrate model behaviour and are not
representative estimates of detection performance.

## Limitations

- Many annotated lesions remain undetected.
- Predicted regions can be oversized and include false detections.
- The baseline used no augmentation.
- Results come from one training seed.
- Checkpoint selection and threshold exploration used validation data.
- The overlap-based lesion-matching rule can credit a detection
  even when its boundary is inaccurate.
- Downsampling alone has not been established as the cause
  of missed lesions.
- DDR test and IDRiD evaluation remain pending.
- Clinical reliability has not been established.

## Role in the proposed framework

This experiment establishes the coarse-only baseline for the
benefit-aware patch-selection framework.

It does not yet demonstrate that high-resolution refinement
recovers missed lesions or that learned selection outperforms
random, probability-based, or uncertainty-based selection.

Those claims require controlled comparisons using fixed
segmentation models, candidate grids, fusion rules, and patch
budgets. Detection performance and total inference cost,
including selector overhead, must be measured together.

Unthresholded, restored probability maps should be used for
patch scoring and selection. The existing evaluation scripts
do not export a complete collection of these maps.

## Training-curve caption

Training and validation behaviour of the coarse U-Net over
50 epochs on DDR. Left: positive-weighted BCE plus soft Dice
loss. Right: pooled validation pixel Dice at resized
1024 × 1024 resolution and threshold 0.5. The lowest validation
loss occurs at epoch 45, while the highest validation Dice
occurs at epoch 31. This resized Dice is a training diagnostic
and differs from original-resolution and lesion-level evaluation.

## Saved artifacts

- `history.csv`: per-epoch losses, Dice, timing, memory,
  and skipped-update counts.
- `settings.yaml`: resolved experiment settings.
- `source_snapshot/`: matching source code, configurations,
  and split manifests.
- `best_dice.pt`: selected epoch-31 checkpoint.
- `best.pt`: lowest-validation-loss checkpoint.
- `last.pt`: resumable epoch-50 checkpoint.
- Validation summaries and per-image results.
- PNG and PDF training curves.

Checkpoint weights and generated outputs belong in shared storage,
not GitHub. Matching source code and documentation should be
shared through the team's reviewed repository workflow.