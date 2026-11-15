# FOV-Restricted Patch U-Net Evaluation

This experiment is separate from the baseline evaluator and writes only to
`outputs/patch_unet_valid_region_fov_v1`. It refuses to use an output directory
that already exists.

The evaluated region is the intersection of `RetinalDataset.valid_mask` and an
estimated retinal field of view. The FOV estimate restores the dataset's
normalized float32 RGB tensor to uint8 and applies the existing strict
`max(R, G, B) > 13` heuristic. This is an image-intensity heuristic, not
anatomical ground truth. In original-resolution mode the dataset validity mask
is all ones, but it is still included in the region intersection.

The dataset reads PIL RGB uint8 pixels and divides by 255. DDR validation uses
no augmentation or mean/std normalization. The evaluator uses
`round(image * 255).to(uint8)` before the strict integer comparison. All 256
possible intensities are tested. Direct checks against decoded RGB files also
matched exactly for the six preview images.

For both reports the evaluator uses the same best checkpoint, 149 DDR validation
images, 0.5 probability threshold, 256-pixel patches, stride 128, and batch size
8. Each image probability map is reconstructed once. The original metrics use
the existing `SegmentationMetricsAccumulator` on the unmasked maps. Restricted
metrics threshold first, mask prediction and annotation, then reuse that same
accumulator's pixel counts and 8-connected one-to-one lesion matching. A lesion
crossing the FOV boundary is therefore evaluated only by its in-region portion;
connected components are recomputed after masking. Images with no valid pixels
are explicitly skipped in restricted aggregates.

Aggregate pixel metrics pool TP/FP/FN rather than averaging per-image scores.
Lesion sensitivity pools matched and annotated components. False positives per
image divides unmatched predicted components by evaluated (not skipped) images.
An image becomes empty if its masked annotation contains no components. The
baseline zero-denominator convention is retained (ratio = 1). If every region
is empty, restricted metrics are unavailable (`null`), not perfect.
Coverage is pixel-weighted across all images, including skipped images.
Excluded annotation percentage is 100 times excluded annotation pixels divided
by all annotation pixels, or `null` if there are no annotation pixels.
Exclusion counts include skipped images; original metrics evaluate all images.

The JSON report includes both metric sets, per-image metrics, estimated region
coverage, excluded annotation and prediction pixel counts, and empty-image
statistics. Six evenly spaced validation images receive FOV overlay PNGs before
model inference begins. Review these overlays before interpreting the aggregate
restricted scores: dark retinal tissue may be excluded and bright artifacts may
be included by the heuristic.

## Run on AIStation

Run from the repository root in the original evaluation environment, using the
exact `best.pt` used for the published baseline. If that file is stored elsewhere,
replace only the checkpoint path. Do not substitute a newly trained model.

```bash
python -m src.evaluation.full_image_valid_region --checkpoint outputs/patch_unet_baseline_50ep_optimized_v1/best.pt --device cuda --output-dir outputs/patch_unet_valid_region_fov_v1
```

The command requires 149 validation records and creates six overlays before
inference, followed by `report.json` and `overlay_manifest.json`. The report
records the checkpoint/manifest SHA-256 hashes, checkpoint epoch, model config,
Torch version, inference settings, and image IDs. Existing output directories
are rejected. There is no training, checkpoint saving, or checkpoint selection.
Compare the original report scores with the published baseline before drawing
conclusions about the restricted scores.

To preview FOV without a checkpoint or inference:

```bash
python -m src.evaluation.full_image_valid_region --overlays-only --output-dir outputs/patch_unet_fov_preview_v1
```

## Local Preview and Limitations

All six PNGs under `outputs/patch_unet_fov_preview_v1/fov_overlays/` were visually
reviewed. The samples are evenly spaced manifest records, not selected using
model performance. Indexes below are zero-based.

| Index | Image ID | Estimated FOV coverage |
| --- | --- | --- |
| 0 | 007-2846-100 | 43.5794% |
| 30 | 007-5881-300 | 99.9998% |
| 59 | 007-6130-300 | 79.7355% |
| 89 | 20170502085516832 | 53.3745% |
| 118 | 20170519153000176 | 43.2794% |
| 148 | 20170629163635747 | 43.2548% |

Image `007-5881-300` has dark border RGB values `[17,17,17]`, so the agreed
heuristic includes nearly the entire frame, including visible non-retinal
border. The other five previews approximately follow the visible fundus
boundary. No annotated pixels were excluded in these six samples; this does
not establish annotation retention across all 149 images. The threshold is
unchanged, and this limitation must accompany interpretation of the scores.

The actual AIStation best checkpoint is unavailable locally. No local full-set
model scores or remote checkpoint compatibility are claimed. Generated preview
outputs are ignored by Git under `/outputs/`.
