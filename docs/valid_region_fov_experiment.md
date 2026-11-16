# FOV-Restricted Patch U-Net Evaluation

This experiment is separate from the baseline evaluator. Its default output is
`outputs/patch_unet_valid_region_fov_v1`, and it refuses to use an output directory
that already exists. The completed AIStation run used
`outputs/patch_unet_valid_region_fov_v2`; its transferred results are in
`outputs/fov_report_bundle/report.json` and `overlay_manifest.json`.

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

## Actual Full-Validation Results

The transferred AIStation report contains all 149 DDR validation images, with
149 evaluated and zero skipped in the restricted evaluation. The original
metrics reproduce the previously reported baseline to its published precision
(Dice 0.42584, IoU 0.27052, precision 0.42604, sensitivity 0.42565).

Values below are taken from `report.json`, rounded to 12 decimal places. Deltas
are FOV-restricted minus original, calculated before rounding; score deltas are
on the [0,1] scale, not percentages.

| Metric | Original full image | FOV-restricted | Delta |
| --- | --- | --- | --- |
| Dice | 0.425843673124 | 0.425896722282 | +0.000053049158 |
| IoU | 0.270521844529 | 0.270564662631 | +0.000042818101 |
| Precision | 0.426040262374 | 0.426146471915 | +0.000106209541 |
| Sensitivity | 0.425647265216 | 0.425647265216 | 0.000000000000 |
| Lesion sensitivity | 0.544600938967 | 0.544600938967 | 0.000000000000 |
| False positives per image (unmatched components) | 10.006711409396 | 10.000000000000 | -0.006711409396 |
| Empty-ground-truth images | 17 | 17 | 0 |
| False-positive components on empty images (total) | 205 | 205 | 0 |

Verification against the JSON checked the 149 image IDs and per-image records,
per-image count sums, pooled and per-image pixel metric formulas, false-positive
component totals, empty-image statistics, and unchanged per-image lesion
sensitivity. The aggregate lesion-sensitivity value is reported directly from
the JSON; raw lesion-match/annotation-component counts are not included in the
bundle, so its pooled numerator and denominator cannot be independently
reconstructed from this bundle alone. All six entries in
`overlay_manifest.json` exactly match `experiment.overlay_samples` in the
report, including their image IDs, indexes, paths, and coverage values.

### Coverage and Excluded Pixels

The effective region contains **476,187,831 / 845,026,984 pixels**, giving
`region_coverage = 0.5635178994473389`, or **56.35%**. This is the sum of retained
pixels divided by the sum of image pixels, not the average of 149 per-image
percentages. Larger images therefore contribute more to the denominator.
The remaining **368,839,153 pixels (43.65%)** are excluded by the heuristic.
Because original-resolution `valid_mask` is all ones, coverage here measures the
intensity-based FOV estimate, not letterbox padding or an anatomical retinal-area
measurement. The report's `estimated_fov_coverage` equals `region_coverage`.

All **176,705 annotated lesion pixels** are retained: excluded ground-truth
pixels are **0 (0.0%)**. Only **44 of 176,542 original predicted-positive pixels**
are excluded, approximately **0.024923%**. These occur in two images:
`007-4035-200` (31 pixels) and `007-6262-300` (13 pixels).

| Pixel count | Original full image | FOV-restricted |
| --- | --- | --- |
| True positives | 75,214 | 75,214 |
| False positives | 101,328 | 101,284 |
| False negatives | 101,491 | 101,491 |
| Predicted-positive pixels | 176,542 | 176,498 |

Restricted TP/FP/FN are stored in the JSON. Original counts are reconstructed
from the per-image records and the zero excluded annotations; they reproduce
the original aggregate metrics exactly. Since there is no annotation outside
the region, all 44 excluded predicted-positive pixels were false positives
under the annotation-based evaluation. TP and FN do not change. Consequently,
pixel sensitivity is identical, while Dice, IoU, and precision increase only
slightly. The rejected region consists almost entirely of predicted-negative,
annotation-negative pixels; removing these true negatives cannot change these
metrics because their formulas contain no true-negative term.

The net unmatched predicted-component count decreases from **1,491 to 1,490**,
explaining the reduction of **1/149** in false positives per image. Lesion
sensitivity and the empty-image statistics remain unchanged. The large reduction
in evaluated area therefore produces negligible score changes: the thresholded
model already predicted almost no positives outside this estimated region.
This is a change of evaluation domain, not an improvement in the trained model,
and no statistical-significance claim is made.

### Checkpoint and Inference Provenance

The following values are recorded by the AIStation report:

- Checkpoint: `/124040088/patch-unet-code/outputs/patch_unet_baseline_50ep_optimized_v1/best.pt`.
- Saved checkpoint epoch: **40**.
- Checkpoint SHA256: `e143ce201aed5e7d873e661f5b35dcfc49219315f7c6c90555e76b5363cd6fb3`.
- Validation manifest SHA256: `81edc8fd5d5585cb80adff1e13d8affb89a780cb363531872b1c90b88126e39f`.
- Dataset: DDR, split `valid`, mode `original`, 149 images, no augmentation.
- Patch U-Net: 3 input channels, 1 output channel, widths `[16,32,64,128]`, GroupNorm maximum groups 8.
- Inference: patch size **256**, stride **128**, batch size **8**, threshold **0.5**, CUDA, AMP disabled.
- Reconstruction: `src.inference.patch_inference_optimized.reconstruct_probability_map`, once per image; both evaluations consume the same reconstructed map.
- Torch version: `2.4.0a0+f70bd71a48.nv24.06`.

The local validation manifest's SHA256 and image ordering match the transferred
report. Checkpoint identity and epoch above are provenance reported by AIStation;
the actual checkpoint is not available locally for independent rehashing or
compatibility testing. Baseline evaluation, training, and checkpoint selection
remain unchanged.

## Run on AIStation

Run from the repository root in the original evaluation environment, using the
exact `best.pt` used for the published baseline. If that file is stored elsewhere,
replace only the checkpoint path. Do not substitute a newly trained model.

```bash
python -m src.evaluation.full_image_valid_region --checkpoint outputs/patch_unet_baseline_50ep_optimized_v1/best.pt --device cuda --output-dir outputs/patch_unet_valid_region_fov_v3
```

The command requires 149 validation records and creates six overlays before
inference, followed by `report.json` and `overlay_manifest.json`. The report
records the checkpoint/manifest SHA-256 hashes, checkpoint epoch, model config,
Torch version, inference settings, and image IDs. Existing output directories
are rejected. There is no training, checkpoint saving, or checkpoint selection.
The example uses a fresh `v3` directory to avoid overwriting the completed `v2`
run. Compare the original report scores with the published baseline before
drawing conclusions about any rerun's restricted scores.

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
boundary. The six transferred overlay-manifest entries identify these same
samples and coverage values. The full report now confirms zero excluded
annotation pixels across all 149 images, but annotation retention does not
validate anatomical FOV accuracy. The threshold remains unchanged.

Intensity thresholds can include non-retinal background or artifacts above the
cutoff and exclude dark retinal tissue below it. They are sensitive to exposure,
illumination, and image encoding; they do not provide anatomical ground truth.
Masking can also truncate or split connected components at the boundary, changing
lesion counts even without changing inference. These limitations remain despite
zero excluded annotations and unchanged lesion sensitivity in this particular
run. The results describe one checkpoint on one validation split and do not
establish anatomical validity or generalization to other images.

The full-validation scores above are transferred AIStation results, not a local
model rerun. The JSON artifacts and generated overlays remain unchanged and are
ignored by Git under `/outputs/`.
