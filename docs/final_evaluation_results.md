# Final Evaluation Results — DDR Microaneurysm Detection

**Project:** Learning to Select Patches for Microaneurysm Detection in Retinal Images (DDA4220)  
**Date:** 8 December 2026  
**Status:** Frozen held-out quality evaluation and uncached runtime benchmark complete. Internal research record for report and presentation preparation.

Companion documents: [MLP design and experiment log](mlp_selector_experiments.md) and [Frozen test protocol](frozen_test_protocol.md). The latter was described in the project discussion; it was not available for direct inspection during this consolidation.

## 1. Executive summary

- Selective refinement is effective: uncertainty at K=25 retains **98.21% of exhaustive equal-fusion Dice**, avoids **91.70% of patch evaluations**, and delivers a **4.84× measured end-to-end speedup**.
- The learned methods do not consistently beat probability or uncertainty in Dice. The prespecified primary learned operating point (hybrid, K=5) has lower Dice than uncertainty and no clear sensitivity or FP advantage on test.
- V4b improves lesion sensitivity relative to uncertainty at K=5 in a secondary comparison; the hybrid reduces false positives at K=25, but at a Dice penalty. Secondary comparisons are exploratory.
- The standalone Patch U-Net recovers some missed lesions but introduces many false positives; equal fusion improves Dice over either network alone.
- V0 is lightweight, whereas the current morphological feature extraction in V4b and hybrid likely dominates inference time. They are slower than exhaustive refinement despite using far fewer high-resolution patches.

## 2. Frozen protocol and provenance

The project used DDR 383 training / 149 validation / 225 test images. The split isolation audit was reported by Codex; this document independently checks agreement of the 225 test image IDs across supplied quality and runtime archives, not the original training manifests. The test set contains 2,041 annotated lesions and 101 images without annotated microaneurysms.

| Setting | Frozen value |
| --- | --- |
| Coarse input | 1024 × 1024; restore probability map to original resolution |
| Patch geometry | Native 256 × 256; stride 128 |
| Overlap aggregation | Uniform average of selected patch predictions |
| Fusion | alpha=0.5 within selected union; coarse unchanged elsewhere |
| Segmentation threshold | Probability >= 0.5 |
| Budgets | 5, 10, 25 patches per image |
| Random seeds | 42, 123, 456, 789, 2026 |
| Hybrid | Within-image average percentile ranks; 75% V4b, 25% uncertainty; stable ties |
| Primary learned operating point | Hybrid K=5, w=0.75, compared with uncertainty at same K |

Coarse-only (alpha=0) and exhaustive equal fusion (alpha=0.5, all candidate patches) are reference methods. Exhaustive direct replacement (alpha=1) is a diagnostic reference, not the primary exhaustive comparator. The original baseline run used alpha=1 only; the corrected run added the prespecified alpha=0 and 0.5 without regenerating predictions or tuning on test.

### Frozen checkpoint identities

- **Coarse U-Net**: `outputs/coarse_unet/final_checkpoints/best_dice.pt`
  - SHA-256: `89d320ff0d34772bb71574dc724be859b05476539679c8d0e058729270394c7c`
- **Patch U-Net**: `outputs/patch_unet/best.pt`
  - SHA-256: `e143ce201aed5e7d873e661f5b35dcfc49219315f7c6c90555e76b5363cd6fb3`
- **V0**: `outputs/selector/selector_best.pt`
  - SHA-256: `39890fbafde6e7ce0e93bb91711c25668246003974902138af6b9f558f96309e`
- **V4b seed 43**: `outputs/selector/expanded_variants/v4b/seed_43/best.pt`
  - SHA-256: `1c434242604f3f8f8d1d9fef15b0c446cb386dfe8616d5f2e0807d0844332ae6`

The hash strings match across the relevant supplied summary metadata. This verifies reported checkpoint identity, not the bytes of the checkpoint files (not supplied).

### Selector definitions

Random uses deterministic per-image seeded shuffling with nested budget prefixes. Probability ranks maximum coarse patch probability; uncertainty ranks mean binary entropy. V0 uses seven coarse probability/entropy features and an MLP 7→32→16→1 (801 parameters). V4b uses 22 features (including connected-component statistics at thresholds 0.3, 0.5 and 0.7) and an MLP 22→32→16→1 (1,281 parameters). Hybrid mixes V4b and uncertainty percentile ranks within each image. No ground truth or Patch U-Net predictions enter deployable selection. The development benefit target was local lesion TP gain minus FP gain, not global Dice gain; see companion experiment log.

### Metrics

Pooled Dice = 2TP/(2TP+FP+FN), pixel precision = TP/(TP+FP), pixel recall = TP/(TP+FN), using pooled pixel confusion counts. Lesion sensitivity is matched lesions / total annotated lesions using 8-connected components and one-to-one overlap matching; FP/image is unmatched predicted components / number of images. Complementarity uses lesion overlap counts and is distinct from one-to-one matching. Random quality metrics are means of the five separately pooled seed results. FROC curves are threshold sweeps for the baselines; selective methods have fixed-threshold operating points only.

## 3. Held-out quality results

### 3.1 Baselines (threshold 0.5)

| Method | Dice | Pixel precision | Pixel recall | Lesion sensitivity | FP/image |
| --- | --- | --- | --- | --- | --- |
| Coarse only | 0.26738 | 21.18% | 36.24% | 47.48% | 10.498 |
| Exhaustive equal fusion | 0.29099 | 24.68% | 35.46% | 50.56% | 11.373 |
| Patch only | 0.26471 | 21.23% | 35.15% | 51.64% | 15.707 |

### 3.2 All selective methods

All methods use alpha=0.5 and threshold=0.5. Random is averaged over five seeds; no test-driven operating-point selection.

#### K = 5

| Method | Dice | Pixel precision | Pixel recall | Lesion sensitivity | FP/image |
| --- | --- | --- | --- | --- | --- |
| Random | 0.26839 | 21.28% | 36.34% | 47.83% | 10.762 |
| Probability | 0.27533 | 22.69% | 35.02% | 46.94% | 10.400 |
| Uncertainty | 0.27167 | 22.77% | 33.67% | 45.76% | 9.764 |
| V0 | 0.26830 | 21.26% | 36.34% | 47.62% | 10.244 |
| V4b | 0.27134 | 21.73% | 36.12% | 46.79% | 9.796 |
| Hybrid | 0.26506 | 21.52% | 34.49% | 45.66% | 9.667 |

#### K = 10

| Method | Dice | Pixel precision | Pixel recall | Lesion sensitivity | FP/image |
| --- | --- | --- | --- | --- | --- |
| Random | 0.27008 | 21.43% | 36.52% | 48.09% | 10.983 |
| Probability | 0.27875 | 23.33% | 34.63% | 46.84% | 10.209 |
| Uncertainty | 0.27759 | 23.57% | 33.75% | 46.35% | 9.671 |
| V0 | 0.26801 | 21.37% | 35.94% | 47.38% | 10.169 |
| V4b | 0.27157 | 21.90% | 35.73% | 47.04% | 9.667 |
| Hybrid | 0.26716 | 21.84% | 34.40% | 46.30% | 9.636 |

#### K = 25

| Method | Dice | Pixel precision | Pixel recall | Lesion sensitivity | FP/image |
| --- | --- | --- | --- | --- | --- |
| Random | 0.27295 | 21.73% | 36.68% | 48.97% | 11.573 |
| Probability | 0.28539 | 24.41% | 34.35% | 47.82% | 10.227 |
| Uncertainty | 0.28579 | 24.43% | 34.43% | 47.62% | 10.182 |
| V0 | 0.27563 | 22.33% | 36.00% | 48.36% | 10.116 |
| V4b | 0.27385 | 22.45% | 35.09% | 47.33% | 9.804 |
| Hybrid | 0.27592 | 22.84% | 34.84% | 47.43% | 9.756 |

### 3.3 Patch budget and candidate count

| K | Selected across 225 images | Candidate fraction | Patch evaluations avoided | Exhaustive / selected count |
| --- | --- | --- | --- | --- |
| 5 | 1125 | 1.66% | 98.34% | 60.27× |
| 10 | 2250 | 3.32% | 96.68% | 30.13× |
| 25 | 5625 | 8.30% | 91.70% | 12.05× |

Total candidates: 67,803 (301.35 per image on average). Patch-count reduction is not an end-to-end speedup.

## 4. Statistical comparisons

Paired image-level percentile bootstrap: 10,000 draws of 225 image IDs with replacement, using NumPy `default_rng(42)` and lexicographically sorted image IDs; the same resample indices are used for each method. Recompute pooled Dice, pooled lesion sensitivity, and FP/image from saved `accumulator_state` counts on every draw. Differences are learned method minus uncertainty at the same budget. Intervals are nominal 95% (2.5th and 97.5th percentiles); no multiplicity correction. These intervals were recomputed for this document and may differ slightly from earlier conversational estimates.

### Hybrid, K=5 vs uncertainty (primary)

| Metric | Difference | 95% CI |
| --- | --- | --- |
| Dice | -0.00660 | [-0.01182, -0.00179] |
| Lesion sensitivity | -0.098 pp | [-1.001, +0.782] pp |
| FP/image | -0.098 | [-0.284, +0.093] |

### V4b, K=5 vs uncertainty (secondary, exploratory)

| Metric | Difference | 95% CI |
| --- | --- | --- |
| Dice | -0.00033 | [-0.00943, +0.00929] |
| Lesion sensitivity | +1.029 pp | [+0.133, +1.926] pp |
| FP/image | +0.031 | [-0.156, +0.218] |

### V0, K=5 vs uncertainty (secondary, exploratory)

| Metric | Difference | 95% CI |
| --- | --- | --- |
| Dice | -0.00337 | [-0.01337, +0.00688] |
| Lesion sensitivity | +1.862 pp | [+0.837, +2.913] pp |
| FP/image | +0.480 | [+0.244, +0.720] |

### Hybrid, K=25 vs uncertainty (secondary, exploratory)

| Metric | Difference | 95% CI |
| --- | --- | --- |
| Dice | -0.00987 | [-0.01745, -0.00265] |
| Lesion sensitivity | -0.196 pp | [-1.122, +0.628] pp |
| FP/image | -0.427 | [-0.658, -0.200] |

Interpretation: the primary hybrid comparison shows a Dice penalty and no clear advantage in sensitivity or FP/image. V4b K=5 detects 21 additional matched lesions with seven additional false positives over all 225 images. V0 K=5 improves sensitivity but increases false positives. Hybrid K=25 yields 96 fewer false positives than uncertainty, with lower Dice. A confidence interval spanning zero does not demonstrate equivalence. Do not retrospectively redefine the primary comparison. Baseline per-image files contain complementarity rather than pixel confusion counts; baseline paired Dice/FP intervals cannot be reconstructed from these archives alone.

### Validation-to-test transfer of the primary hybrid

| Difference vs uncertainty | Validation | Test |
| --- | --- | --- |
| Dice | -0.00529 | -0.00660 |
| Lesion sensitivity (pp) | +0.58685 | -0.09799 |
| FP/image | -0.21477 | -0.09778 |

The validation sensitivity improvement did not generalize; the false-positive reduction became smaller. Validation was used for configuration selection.

## 5. Refinement network diagnosis

### Lesion complementarity (any-overlap diagnostic)

| Outcome | Patch only | Equal fusion |
| --- | --- | --- |
| Detected by both coarse and refined | 817 | 888 |
| Coarse only (lost after refinement) | 154 | 83 |
| Refined only (recovered) | 239 | 145 |
| Neither | 831 | 925 |

| Method | FP on 101 lesion-free images | FP per lesion-free image |
| --- | --- | --- |
| Coarse | 1572 | 15.56 |
| Patch only | 2189 | 21.67 |
| Equal fusion | 1663 | 16.47 |

Patch-only processing recovers 239 coarse-missed lesions but loses 154 coarse detections. Its higher sensitivity comes with substantially higher false positives. Equal fusion preserves more coarse detections and improves pooled Dice. This supports refinement reliability as a bottleneck, but not as the sole cause: validation oracle gains show that useful refinement is available when the right patches are identified.

Possible mechanisms (not established by controlled ablations): local patches lack global context; positive-patch oversampling (target 50% in the development log) may change the training distribution; no explicit hard-negative mining; overlap averaging may dilute predictions. Do not claim any of these caused the observed errors without new evidence. Both networks also show lower test Dice than their previously documented validation results (coarse ~0.4220, patch ~0.4258, equal fusion ~0.4646). This is consistent with a broader generalization issue; the cause is not isolated.

## 6. End-to-end runtime benchmark

### Methodology

Corrected v2 runner: `scripts/benchmark_frozen_selectors.py`. NVIDIA GeForce RTX 2080 Ti; PyTorch `2.4.0a0+f70bd71a48.nv24.06`; four CPU threads; patch batch size 8; three warm-up images. 225 images × 32 configurations = 7,200 measured runs, plus warm-up. Cumulative measured inference time is 71.72 minutes (not total wall-clock job time).

According to the corrected runner implementation report, dataset samples are loaded before timing, CUDA is synchronized around independent inference, and coarse inference, candidate generation, feature extraction/scoring, selected patch inference and reconstruction/fusion are included when applicable. Coarse-only skips patch operations. Disk I/O, checkpoint loading, preprocessing outside the inference function, logging, metrics and output writes are excluded. No prediction cache is used for timing. The metadata confirms settings; this consolidation does not independently execute the runner or establish numerical prediction equivalence with the cached pipeline. Use only v2, not the earlier flawed timing run.

### Mean latency (ms/image)

| Method | K=5 | K=10 | K=25 |
| --- | --- | --- | --- |
| Random | 66.30 | 77.25 | 97.89 |
| Probability | 75.06 | 82.22 | 102.27 |
| Uncertainty | 73.04 | 80.24 | 100.40 |
| V0 | 79.98 | 86.59 | 106.82 |
| V4b | 2708.74 | 2725.79 | 2741.80 |
| Hybrid | 2806.08 | 2809.00 | 2817.12 |

Coarse-only: 37.34 ms. Exhaustive equal fusion: 486.24 ms. Random means pool all five seeds with equal numbers of images.

### Speedup (exhaustive mean / method mean)

| Method | K=5 | K=10 | K=25 |
| --- | --- | --- | --- |
| Random | 7.334× | 6.294× | 4.967× |
| Probability | 6.478× | 5.914× | 4.754× |
| Uncertainty | 6.657× | 6.060× | 4.843× |
| V0 | 6.079× | 5.616× | 4.552× |
| V4b | 0.180× | 0.178× | 0.177× |
| Hybrid | 0.173× | 0.173× | 0.173× |

Values below 1 indicate a slowdown.

### Latency distribution (ms)

Standard deviation uses population SD (`ddof=0`), matching the saved benchmark summary. For random, the distribution pools 1,125 seed-image measurements per budget; these are not independent images.

| Method | K | Measurements | Mean | Median | SD | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| Coarse | 0 | 225 | 37.34 | 37.02 | 4.98 | 41.55 |
| Exhaustive | all | 225 | 486.24 | 442.55 | 211.09 | 952.79 |
| Random | 5 | 1125 | 66.30 | 56.66 | 28.95 | 127.93 |
| Random | 10 | 1125 | 77.25 | 69.40 | 28.24 | 140.99 |
| Random | 25 | 1125 | 97.89 | 90.40 | 28.64 | 163.27 |
| Probability | 5 | 225 | 75.06 | 64.23 | 32.77 | 145.06 |
| Probability | 10 | 225 | 82.22 | 71.74 | 32.17 | 156.07 |
| Probability | 25 | 225 | 102.27 | 92.83 | 32.00 | 173.45 |
| Uncertainty | 5 | 225 | 73.04 | 62.34 | 32.14 | 141.19 |
| Uncertainty | 10 | 225 | 80.24 | 69.61 | 31.97 | 153.76 |
| Uncertainty | 25 | 225 | 100.40 | 90.91 | 31.55 | 169.77 |
| V0 | 5 | 225 | 79.98 | 68.57 | 35.25 | 152.73 |
| V0 | 10 | 225 | 86.59 | 76.15 | 33.65 | 163.95 |
| V0 | 25 | 225 | 106.82 | 97.33 | 32.83 | 181.04 |
| V4b | 5 | 225 | 2708.74 | 2423.20 | 1257.96 | 5502.83 |
| V4b | 10 | 225 | 2725.79 | 2433.61 | 1242.83 | 5494.90 |
| V4b | 25 | 225 | 2741.80 | 2422.97 | 1240.97 | 5501.79 |
| Hybrid | 5 | 225 | 2806.08 | 2508.81 | 1257.42 | 5580.65 |
| Hybrid | 10 | 225 | 2809.00 | 2511.58 | 1256.05 | 5578.32 |
| Hybrid | 25 | 225 | 2817.12 | 2519.41 | 1257.68 | 5573.97 |

### Morphological feature overhead

At K=25 V4b takes 2,741.80 ms/image vs 106.82 ms for V0 (25.67× as long) and 486.24 ms for exhaustive fusion (5.64× as long). Hybrid is 5.79× as slow as exhaustive. V4b latency is nearly independent of K within the tested range. Pearson correlation between candidate count and V4b K=25 latency is 0.998447 across 225 images. Together these support the hypothesis that connected-component feature extraction over all candidates dominates latency, not the tiny MLP forward pass. Component-level profiling was not performed; the correlation does not establish exact time attribution. These results are implementation- and hardware-specific.

## 7. Joint quality–runtime comparison

### K=25 and reference baselines

| Method | Dice | Lesion sensitivity | FP/image | Mean latency (ms) | Speedup |
| --- | --- | --- | --- | --- | --- |
| Coarse | 0.26738 | 47.48% | 10.498 | 37.34 | 13.020× |
| Exhaustive | 0.29099 | 50.56% | 11.373 | 486.24 | 1.000× |
| Random | 0.27295 | 48.97% | 11.573 | 97.89 | 4.967× |
| Probability | 0.28539 | 47.82% | 10.227 | 102.27 | 4.754× |
| Uncertainty | 0.28579 | 47.62% | 10.182 | 100.40 | 4.843× |
| V0 | 0.27563 | 48.36% | 10.116 | 106.82 | 4.552× |
| V4b | 0.27385 | 47.33% | 9.804 | 2741.80 | 0.177× |
| Hybrid | 0.27592 | 47.43% | 9.756 | 2817.12 | 0.173× |

Uncertainty K=25 retains 98.21% of exhaustive Dice (ratio, not statistical equivalence), improves Dice by 6.89% relative to coarse-only, reduces FP/image by approximately 3%, and reduces mean latency by 79.35% relative to exhaustive. It is the strongest observed Dice–latency compromise among the tested selective methods at K=25. This is a descriptive finding, not a new prespecified primary model. Exhaustive fusion retains higher sensitivity, while hybrid has lower FP/image but a severe latency penalty.

## 8. Discussion and limitations

1. **Refinement reliability:** High resolution alone does not guarantee better segmentation. Patch-only predictions introduce many false positives and can erase correct coarse detections. Fusion mitigates this problem.
2. **Learnability and objective alignment:** The original local TP-minus-FP target is sparse and ignores overlap interactions and global Dice. V4b improved local benefit ranking in development (see companion log), but this did not consistently improve downstream segmentation.
3. **Generalization:** The primary hybrid validation advantage did not survive held-out testing. Both segmentation networks also show lower held-out Dice. The sources do not isolate image, annotation, checkpoint or prevalence effects.
4. **Efficiency:** Fewer patch evaluations alone are insufficient. Candidate-level feature cost can outweigh saved GPU computation. V0 remains inexpensive but less competitive in Dice; V4b and hybrid are not efficient with the current extractor.
5. **Statistical scope:** Secondary comparisons are exploratory and unadjusted. No equivalence or noninferiority margin was prespecified. Image-level bootstrap assumes images are the relevant independent sampling units; patient-level clustering is not verified.
6. **Evaluation scope:** DDR only for the frozen held-out comparison; no verified external IDRiD result in these archives. Selective FROC points are not full curves. Test thresholds and budgets must not be retuned. Runtime excludes disk I/O and some preprocessing and reflects this particular hardware and implementation; no component-level profile or repeated hardware sessions are established here.

## 9. Suggested report conclusion

Selective high-resolution refinement can substantially reduce inference cost while preserving much of exhaustive segmentation quality. On the held-out DDR test set, uncertainty-based selection of 25 patches retains 98.21% of exhaustive equal-fusion Dice, avoids 91.70% of patch evaluations, and achieves a 4.84× end-to-end speedup. Learned benefit prediction does not consistently outperform simple heuristics. Morphological features improve local ranking in development but introduce substantial computational overhead, and the primary hybrid configuration does not demonstrate a clear detection advantage on test. These results highlight the importance of refinement reliability, generalization of benefit estimates, alignment of training objectives with downstream metrics, and low-cost selection features.

Future work (not part of frozen results): context-aware patch refinement, hard-negative mining, overlap-aware benefit targets, inexpensive or vectorized morphology, further independent external validation, and patient-aware uncertainty estimates where identifiers permit. Do not present these as completed experiments.

## 10. Reproducibility and source map

All test tables were extracted from supplied summary JSON or recomputed from supplied per-image runtime/count records. The corrected baseline archive supersedes the original baseline for the primary comparison. Keep raw outputs outside Git if large; version-control this document and protocol.

| Source archive / repository output directory | Evidence |
| --- | --- |
| `ddr_test_final_results.zip` / `outputs/ddr_test_frozen_v0/` | 24 configurations; V0 and heuristic summaries, per-image accumulator states, random seed aggregate |
| Same ZIP / `outputs/ddr_test_frozen_v4b_hybrid/` | 6 configurations; V4b and hybrid summaries and per-image states |
| `ddr_test_baselines_corrected.zip` / `outputs/ddr_test_frozen_baselines_corrected/` | Three fusion configurations, 30 threshold rows, FROC/PR CSVs, 225 complementarity records |
| `ddr_test_frozen_runtime_v2.zip` / `outputs/ddr_test_frozen_runtime_v2/` | `run.json`, `runtime_summary.csv`, `per_image_runtime.csv`, `progress.json`, 225 per-image JSON records |
| `ddr_valid_v4b_uncertainty_hybrid.zip` | Validation hybrid comparison, used for primary transfer comparison |
| `mlp_selector_experiments.md` | Development history, validation baseline figures and prior OOF/oracle findings; not independently re-audited in full here |

### Verification performed during consolidation

- Checked all three test archives directly, including 225 matching image IDs, 30 complete selective configurations, 32 runtime configurations and 7,200 unique runtime rows.
- Matched segmentation and selector checkpoint hash metadata across relevant summaries and runtime metadata.
- Recomputed runtime means and checked agreement with every saved per-seed/configuration summary; recomputed distribution statistics, speedups, candidate-count correlation and paired bootstrap intervals.
- Summed baseline complementarity records and used corrected alpha=0, 0.5, 1 summaries at threshold 0.5.
- No training, inference, test tuning or external research performed. No checkpoint binaries or live repository inspected. Baseline confidence intervals remain unavailable from supplied counts.

### Suggested report figures

- Dice vs K (all selective methods, coarse and exhaustive reference lines).
- FROC baseline curves with selective fixed-threshold markers (label the distinction).
- Mean latency vs K (log y-axis), and Dice vs mean latency (log x-axis).
- Paired difference forest plot with primary comparison distinguished from exploratory secondary comparisons.
- Lesion complementarity and FP counts on lesion-free images.


## 11. External evaluation update (8 December 2026)

The DDR results above are preserved as a dataset-specific record. The subsequent [external IDRiD evaluation](external_idrid_evaluation.md) uses the same frozen models and settings on 27 official test images. Coarse-only Dice is 0.3598, exhaustive fusion Dice is 0.2434, and patch-only FP/image is 79.556. No tested selective method exceeds coarse-only Dice on IDRiD, although learned methods outperform uncertainty there. Consequently, the DDR quality–runtime conclusion must not be generalized to IDRiD. Runtime was measured only on DDR. The report should discuss refinement reliability under distribution shift and distinguish fixed absolute budgets from candidate fractions.
