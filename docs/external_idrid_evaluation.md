# External IDRiD Evaluation — Frozen DDR Models

**Project:** DDA4220 — Learning to Select Patches for Microaneurysm Detection in Retinal Images  
**Date:** 8 December 2026  
**Scope:** External quality evaluation only; no IDRiD runtime benchmark.

Companion: [DDR results](final_evaluation_results.md), [protocol](frozen_test_protocol.md), [MLP development](mlp_selector_experiments.md).

## 1. Setup and provenance

The repository audit reported 54 official training images and 27 official test images, with matching binary MA masks and 4288 × 2848 dimensions. Only test IDs IDRiD_55–IDRiD_81 were evaluated in this run. The audit reported no IDRiD training or model-selection artifacts, but legacy IDRiD results exist; confirm with teammates that they did not influence design before calling this strictly untouched external validation. No IDRiD fine-tuning or threshold optimization was performed in this workflow.

The uploaded archive directly confirms 27 completed images per job, 30 selective configurations, matching test manifest and segmentation hashes, 256/128 native patch geometry, FP32 cached predictions, threshold 0.5, alpha 0.5 for selective refinement, and hybrid weight 0.75. All four checkpoint identities are listed in the companion protocol.

Test manifest SHA-256: `ca114bedc608f1443c5ee8e7e9f92981564370d3b6bcd151acfd731f86f9e74c`.

## 2. Baselines at threshold 0.5

| Metric | Coarse (α=0) | Patch replacement (α=1) | Exhaustive fusion (α=0.5) |
|---|---:|---:|---:|
| Dice | 0.3598 | 0.1913 | 0.2434 |
| Lesion sensitivity | 36.31% | 37.70% | 36.77% |
| FP/image | 6.407 | 79.556 | 9.111 |
| Pixel precision | 55.41% | 33.49% | 69.22% |
| Pixel recall | 26.64% | 13.39% | 14.77% |

Patch replacement reduces Dice substantially and generates many more false positives. Equal fusion also reduces Dice compared with coarse-only inference on IDRiD, unlike DDR. Patch-only refers to exhaustive replacement within the candidate union.

## 3. Full selective results

Random is the arithmetic mean of the five seed-specific pooled metrics; other methods have one frozen checkpoint/configuration per budget. Dice and pixel precision/recall are pooled pixel metrics; lesion sensitivity is pooled one-to-one lesion matching; FP/image is total unmatched predicted lesions divided by image count.

### Dice

| Method | K=5 | K=10 | K=25 |
|---|---:|---:|---:|
| Random | 0.3559 | 0.3536 | 0.3438 |
| Probability | 0.3308 | 0.3151 | 0.2725 |
| Uncertainty | 0.3103 | 0.3002 | 0.2648 |
| V0 | 0.3439 | 0.3365 | 0.3201 |
| V4b | 0.3482 | 0.3342 | 0.3049 |
| Hybrid | 0.3262 | 0.3079 | 0.2949 |

### Lesion sensitivity

| Method | K=5 | K=10 | K=25 |
|---|---:|---:|---:|
| Random | 36.42% | 36.66% | 36.83% |
| Probability | 36.13% | 35.67% | 33.46% |
| Uncertainty | 33.18% | 32.81% | 31.89% |
| V0 | 34.56% | 34.01% | 33.18% |
| V4b | 34.65% | 34.56% | 33.18% |
| Hybrid | 34.10% | 33.09% | 32.72% |

### FP/image

| Method | K=5 | K=10 | K=25 |
|---|---:|---:|---:|
| Random | 6.763 | 7.126 | 7.956 |
| Probability | 6.741 | 6.556 | 6.630 |
| Uncertainty | 5.741 | 5.370 | 5.481 |
| V0 | 6.148 | 5.963 | 5.444 |
| V4b | 6.444 | 6.296 | 5.889 |
| Hybrid | 6.037 | 5.963 | 6.037 |

### Pixel precision

| Method | K=5 | K=10 | K=25 |
|---|---:|---:|---:|
| Random | 55.41% | 55.61% | 55.91% |
| Probability | 56.47% | 56.85% | 59.05% |
| Uncertainty | 57.14% | 60.19% | 63.32% |
| V0 | 56.82% | 57.41% | 58.84% |
| V4b | 56.77% | 56.47% | 57.28% |
| Hybrid | 56.63% | 56.99% | 59.44% |

### Pixel recall

| Method | K=5 | K=10 | K=25 |
|---|---:|---:|---:|
| Random | 26.21% | 25.92% | 24.82% |
| Probability | 23.39% | 21.80% | 17.71% |
| Uncertainty | 21.30% | 19.99% | 16.74% |
| V0 | 24.65% | 23.80% | 21.98% |
| V4b | 25.11% | 23.73% | 20.77% |
| Hybrid | 22.91% | 21.09% | 19.61% |

All six selective methods have decreasing Dice as K increases; none exceeds coarse-only Dice at these budgets. Learned methods outperform uncertainty in Dice at all three budgets, but that is not evidence that refinement improves coarse predictions. Random has the highest selective Dice; it may leave more useful coarse predictions untouched, a hypothesis rather than a demonstrated mechanism.

## 4. Candidate budget and lesion complementarity

| K | IDRiD selected patches | IDRiD fraction | DDR fraction (reported) |
|---:|---:|---:|---:|
| 5 | 135 | 0.69% | 1.66% |
| 10 | 270 | 1.38% | 3.32% |
| 25 | 675 | 3.44% | 8.30% |

IDRiD has 19,602 candidates (726 per image), compared with 67,803 on DDR test. Equal absolute budgets do not imply equal coverage.

| Fusion | Both | Coarse only | Refined only | Neither | Total lesions |
|---|---:|---:|---:|---:|---:|
| uniform_a0 | 395 | 0 | 0 | 690 | 1085 |
| uniform_a0.5 | 282 | 113 | 117 | 573 | 1085 |
| uniform_a1 | 237 | 158 | 172 | 518 | 1085 |

Complementarity is based on lesion overlap, not necessarily one-to-one matches. Do not derive the primary sensitivity metric from these counts.

## 5. Paired uncertainty estimates

10,000 paired image-level percentile bootstrap resamples, NumPy default_rng seed 42. Each resample uses the same 27 image indices for both methods and recomputes pooled metrics from counts. These are nominal intervals, not adjusted for multiple comparisons. The hybrid K=5 comparison is the carried-forward primary learned operating point from DDR; external analysis was added after DDR evaluation.

| Comparison (method minus uncertainty at same K) | Metric | Difference | 95% interval |
|---|---|---:|---:|
| Hybrid, K=5 | Dice | +0.01593 | [+0.00489, +0.02761] |
| Hybrid, K=5 | Lesion sensitivity (pp) | +0.92166 | [-0.07863, +2.00214] |
| Hybrid, K=5 | FP/image | +0.29630 | [-0.25926, +0.85185] |
| V4b, K=5 | Dice | +0.03791 | [+0.02216, +0.05613] |
| V4b, K=5 | Lesion sensitivity (pp) | +1.47465 | [+0.33610, +2.85460] |
| V4b, K=5 | FP/image | +0.70370 | [+0.11111, +1.29630] |
| V0, K=25 | Dice | +0.05525 | [+0.03450, +0.08184] |
| V0, K=25 | Lesion sensitivity (pp) | +1.29032 | [-0.71494, +3.27603] |
| V0, K=25 | FP/image | -0.03704 | [-0.88889, +0.81481] |
| V4b, K=25 | Dice | +0.04008 | [+0.01993, +0.06632] |
| V4b, K=25 | Lesion sensitivity (pp) | +1.29032 | [-0.62309, +3.34191] |
| V4b, K=25 | FP/image | +0.40741 | [-0.55556, +1.44444] |

A positive Dice difference favors learned selection relative to uncertainty, not relative to coarse-only inference. Baseline per-image pixel confusion and one-to-one matching counts are absent in the supplied baseline records; paired baseline intervals cannot be calculated from these records alone.

## 6. Cross-dataset interpretation

| Finding | DDR test | IDRiD test |
|---|---|---|
| Exhaustive equal fusion vs coarse Dice | Improves | Degrades |
| Uncertainty vs learned Dice at K=25 | Uncertainty higher | Learned higher |
| Best observed selective Dice at K=25 | Uncertainty | Random |
| Standalone patch false positives vs coarse | Higher | Much higher |
| Runtime | Measured on RTX 2080 Ti | Not measured |

The observed external failure is consistent with unreliable refinement under distribution shift. Camera appearance, lesion scale, sampling, calibration and lack of context are possible explanations, not established causes. Fixed-K selection forces refinement even when it may be harmful; adaptive abstention is a future research direction, not an evaluated method. The small external sample and prior legacy evaluation limit the strength of conclusions. Do not pool the datasets or claim universal selector superiority.

## 7. Figure and report integration

- Add a two-panel Dice-vs-budget plot (DDR and IDRiD), with dataset-specific coarse and exhaustive reference lines.
- Add baseline Dice and FP/image comparison across datasets, and separate FROC panels: baseline threshold sweeps versus selective fixed-threshold points.
- Add the IDRiD paired comparison intervals and candidate fractions to the appendix or external evaluation section.
- Keep runtime and quality–latency plots DDR-only. Do not use cached analysis elapsed time as inference latency.
- Conclude that selective refinement is effective on DDR under the tested settings, but its benefit depends on refinement reliability and dataset.

## 8. Source map

Source: `idrid_test_final_results.zip`, containing `outputs/idrid_test_frozen_baselines/`, `outputs/idrid_test_frozen_v0/` and `outputs/idrid_test_frozen_v4b_hybrid/` in the repository. Tables are extracted from summary JSON; random results average individual seeds. Complementarity and bootstrap statistics are recomputed from per-image JSON. The local dataset audit and cache generation log are team-reported; raw images, checkpoint binaries and live repository were not inspected here. No inference or training was performed for this document.
