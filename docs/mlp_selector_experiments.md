# MLP Patch Selector: Design and Experiment Log

**Project:** Learning to Select Patches for Microaneurysm Detection in Retinal Images (DDA4220)  
**Status:** Model-development experiments through 7 December 2026; subsequent frozen evaluations completed (see companion documents).  
**Scope:** Selector design, training objectives, feature ablations, generalization, and hybrid selection. This is an internal research record, not the final paper.

## 1. Research objective and controlled setup

We investigate whether a lightweight learned selector can predict which high-resolution patches will benefit from refinement better than random, probability-based, or uncertainty-based selection under a fixed patch budget.

Pipeline: **retinal image → Coarse U-Net → candidate patches → selector → Patch U-Net on selected patches → fusion → final mask**. The selector sees only coarse probabilities at inference time; ground truth and high-resolution patch predictions are used to construct training targets and evaluate oracles, not as selector inputs.

| Setting | Value |
|---|---|
| DDR split | 383 train / 149 validation / 225 held-out test |
| Selector split | 307 OOF training images / 76 OOF selector-validation images |
| Candidate geometry | Native 256 × 256, stride 128 |
| Coarse input | Aspect-preserving resize and padding to 1024 × 1024; restore probabilities to original resolution |
| Validation cache | 149 images, 49,314 candidate patches |
| Budgets | K = 5, 10, 25 (K = 0 is coarse-only) |
| Fusion | Uniform overlap average, then alpha = 0.5 or 1.0 inside selected union; outside unchanged |
| Segmentation threshold | Probability ≥ 0.5 |
| Metrics | Pooled pixel Dice, precision/recall; lesion sensitivity and FP/image using 8-connected components and one-to-one overlap matching |

For the selected union, `p_final = (1-alpha)*p_coarse + alpha*p_patch`, where overlapping selected patch probabilities are averaged. All selector comparisons reuse the same frozen segmentation models. At K=5/10/25, selected patch counts are 745/1490/3725, or 1.51%/3.02%/7.55% of candidates. These are patch-count reductions, not measured end-to-end speedups.

## 2. Original selector (V0)

### Target and training data

The original standalone benefit target for a candidate patch j is:

`B_j = (TP_refined - TP_coarse) - lambda_FP * (FP_refined - FP_coarse)`

Here `lambda_FP = 1`; counts are local lesion-level matches at threshold 0.5, using independent direct replacement of the patch. Positive labels indicate beneficial refinement, zero neutral, negative harmful. This target is not Dice gain and does not account for interactions between selected overlapping patches.

Out-of-fold (OOF) segmentation predictions were used to avoid generating labels on images used to train the corresponding segmentation models. Five folds cover selector-training images and a sixth checkpoint pair covers selector-validation images. The original dataset contains 110,461 patches across 383 images; 20,115 patches belong to selector-validation. The labels are sparse (reported selector-validation proportions: 4.87% positive, 86.55% zero, 8.58% negative). DDR validation was used for segmentation checkpoint selection, so it is not an untouched test set.

### Original input and architecture

Seven features from a restored coarse-probability patch:

1. Maximum probability (`prob_max`).
2. Mean probability (`prob_mean`).
3. Population standard deviation (`prob_std`).
4. 90th percentile (`prob_p90`).
5. Fraction of pixels with probability > 0.5.
6. Mean binary entropy.
7. Maximum binary entropy.

Binary entropy: `H(p) = -p ln(p) - (1-p) ln(1-p)` (numerically stabilized).

MLP: `7 → 32 → 16 → 1`, ReLU hidden layers, no dropout, unbounded scalar output, 801 trainable parameters. Standardization uses training-only mean/std. Original objective: unweighted MSE over all labels, AdamW (learning rate 0.001, weight decay 0.0001), batch 256, up to 100 epochs, patience 10; best checkpoint by validation MSE.

### Why investigate further?

The original selector performed only slightly better than random in downstream Dice at some budgets and lagged uncertainty selection. Reported OOF validation MSE was 0.19474 versus 0.20736 for a zero predictor; pooled Spearman was about 0.199. Low MSE alone was insufficient evidence of useful top-K ranking on sparse labels.

Oracle experiments showed substantial room for improvement: at K=25, alpha=0.5, the standalone-benefit oracle reached Dice 0.47716 and the greedy Dice-gain oracle reached approximately 0.55367. The exhaustive equal-fusion reference reached approximately 0.46461. Oracles use ground truth and are non-deployable diagnostics, not guaranteed theoretical upper bounds. These findings motivated improving selection rather than retraining either U-Net.

## 3. Training-objective ablation (V1–V3)

**Question:** Is the original MLP limited mainly by its training loss or checkpoint-selection criterion?

Keep the seven features, hidden architecture, original labels, image split, and optimizer settings fixed. Train each new variant with seeds 42, 43, and 44.

| Variant | Modification | Motivation |
|---|---|---|
| V0 | MSE; minimum validation MSE | Original control |
| V1 | MSE; maximize mean benefit@5/10/25 | Align checkpoint selection with fixed-budget ranking |
| V2 | Weighted MSE (positive: 4, zero: 1, negative: 2; normalized weights) | Increase emphasis on rare beneficial and harmful patches |
| V3 | Within-image pairwise logistic ranking loss on unequal-label pairs | Learn relative patch order rather than absolute benefit |

Benefit@K is the mean true standalone benefit of the K highest-scored candidates per image, averaged equally across images. It is not final image-level benefit. V3 scores are ranking scores, not calibrated benefit estimates.

Reported OOF seed averages (V0 is one checkpoint):

| Variant | @5 | @10 | @25 |
|---|---:|---:|---:|
| V0 | 0.337 | 0.232 | 0.176 |
| V1 | 0.366 ± 0.008 | 0.291 ± 0.007 | 0.176 ± 0.004 |
| V2 | 0.365 ± 0.009 | 0.279 ± 0.009 | 0.175 ± 0.006 |
| V3 | 0.333 ± 0.005 | 0.275 ± 0.011 | 0.171 ± 0.010 |

V1 improved OOF top-K ranking modestly but did not transfer to improved downstream Dice. V2 did not clearly improve on V1; V3 was the best of these learned selectors in downstream Dice at K=25, but still below uncertainty. The next hypothesis was that the seven statistical features discard information relevant to benefit prediction.

## 4. Feature representation ablation (V4a–V4c)

**Question:** Can morphology and spatial information from coarse maps improve the learned ranking?

The original seven features are invariant to permutations of pixels within a patch. They cannot distinguish a compact lesion-like region from scattered pixels with the same probability distribution. We added nested feature groups while keeping MSE, V1 top-K checkpoint selection, hidden widths, optimizer, labels, and split fixed.

| Variant | Inputs | Parameters | Added information |
|---|---:|---:|---|
| V1 | 7 | 801 | Original statistics (control) |
| V4a | 10 | 897 | p95, p99, fraction of pixels with entropy > 0.6 |
| V4b | 22 | 1,281 | At probability thresholds 0.3, 0.5, 0.7: component count, mean area, maximum area, count of components with area ≤ 64 pixels (12 features) |
| V4c | 24 | 1,345 | Two spatial concentration features, for high probability and high entropy |

Morphology uses patch-local 8-connected components; empty-component statistics are zero. Spatial concentration uses the largest event-pixel count in any cell of a 4×4 grid divided by the total event-pixel count (zero when no events). The event masks use high probability (threshold 0.5) and entropy > 0.6; consult the versioned implementation for exact boundary comparisons. The slightly larger input layers mean parameter count is not perfectly controlled.

### 4.1 Reproducible feature regeneration

Rather than recomputing labels or retraining segmentation models, we obtained all six original coarse checkpoints and the OOF fold manifest from the teammate. We verified checkpoint hashes, image IDs, folds, split roles and every patch coordinate against the original dataset.

- Six-image preflight (4,314 patches): zero values outside tolerance; maximum base-feature absolute error 2.408e-5.
- Full coarse-only regeneration: 383 images, 110,461 × 24 features; all finite, unique candidate rows, original seven columns and labels preserved exactly.
- Full base-feature validation: zero tolerance violations; largest reported absolute error 5.49e-5 (entropy max).
- Recorded generation time: 580.0 s coarse inference + 782.7 s feature extraction (22m 43s, excluding setup/I/O).
- Expanded NPZ SHA-256: `6e4759b9019f8d3f447b8f22409b4d736fdbc77bc206ef9f6db37cc6a67ccac1`.

V4c features were extracted once; V4a and V4b use ordered column prefixes. All nine expanded MLPs were trained with seeds 42, 43, 44. Checkpoints carry schema names, dimensions and training provenance.

### 4.2 Results across seeds

| Variant | Benefit@5 | Benefit@10 | Benefit@25 |
|---|---:|---:|---:|
| V1 | 0.366 ± 0.008 | 0.291 ± 0.007 | 0.176 ± 0.004 |
| V4a | 0.359 ± 0.009 | 0.294 ± 0.005 | 0.176 ± 0.001 |
| V4b | 0.490 ± 0.007 | 0.377 ± 0.004 | 0.178 ± 0.007 |
| V4c | 0.458 ± 0.033 | 0.371 ± 0.005 | 0.174 ± 0.007 |

V4a provided little improvement over V1. Morphology (V4b) improved @5 by about 34% and @10 by about 30% relative to V1, with little change at @25. V4c did not improve the overall result consistently and showed larger seed variability at @5. Small-component count at threshold 0.5 had reported training-only correlation 0.230 with benefit versus 0.145 for maximum probability. Correlation is exploratory, not proof of causality.

Representative checkpoints selected for downstream analysis by maximum OOF validation three-budget average: V1 seed 42, V2 seed 43, V3 seed 44 (earlier representatives); V4a seed 43, V4b seed 43, V4c seed 42. Seed averages above come from the reported training analysis; downstream results below are single representative checkpoints, not seed averages.

## 5. Generalization and distribution shift

**Question:** Does the better OOF ranking transfer to the final frozen segmentation models on DDR validation?

A combined cache-only diagnostic compared the same seven learned checkpoints on OOF selector-validation (76 images / 20,115 patches) and DDR validation (149 images / 49,314 patches). Features, standalone benefit labels and scores were saved for reuse. The run took 1198.1 seconds.

The initial ranking CSV was incorrect (global ranking rather than per-image top-K aggregation, as confirmed in the recovery report). It was preserved for audit. The aggregation-only recovery ranked within each image and averaged equally across images; no inference, label generation or training was repeated. Use `ranking_summary_corrected.csv`, not the original `ranking_summary.csv` for top-K metrics.

### 5.1 Corrected OOF ranking (representative checkpoints)

The following table is independently recomputed from the uploaded OOF candidate arrays, using stable descending score ordering within each image.

| Selector | @5 | @10 | @25 |
|---|---:|---:|---:|
| probability | 0.0947 | 0.0605 | 0.0337 |
| uncertainty | 0.1526 | 0.1355 | 0.0763 |
| v0 | 0.3368 | 0.2316 | 0.1758 |
| v1 | 0.3737 | 0.2842 | 0.1716 |
| v2 | 0.3711 | 0.2671 | 0.1737 |
| v3 | 0.3395 | 0.2671 | 0.1674 |
| v4a | 0.3711 | 0.3000 | 0.1753 |
| v4b | 0.4974 | 0.3776 | 0.1774 |
| v4c | 0.4816 | 0.3724 | 0.1816 |
| oracle | 1.1789 | 0.9474 | 0.5521 |

### 5.2 Corrected DDR ranking (reported recovery)

| Selector | @5 | @10 | @25 |
|---|---:|---:|---:|
| Probability | -0.0067 | — | — |
| Uncertainty | 0.0215 | — | — |
| V0 | 0.0376 | — | — |
| V4b | 0.2081 | 0.1282 | 0.0446 |
| V4c | — | 0.1389 | 0.0505 |
| Standalone-benefit oracle | 1.1557 | 0.8913 | 0.5170 |

Dashes indicate numbers not supplied in the recovery report; consult the full corrected CSV in the repository. V4b retains 41.8% of its OOF benefit@5 versus 11.2% for V0. V4b's absolute DDR benefit@5 advantage over V0 is 0.1705. V4c leads the reported learned results at K=10/25; V4b leads at K=5. The available oracle benefit declines only modestly, so fewer available beneficial patches do not fully explain the learned degradation.

V4b top-5 beneficial/harmful selection rates shift from 52.4%/12.1% (OOF) to 34.9%/20.3% (DDR). Pooled Spearman declines from 0.2088 to 0.1732 for V4b and 0.2091 to 0.1784 for V4c. Global correlation and extreme-tail ranking measure different behavior. Reported feature distributions also shift (e.g., lower small-component counts and entropy on DDR); mean true benefit changes from about -0.0449 to -0.0682. These are evidence of distribution differences, not proof that a particular shift caused the degradation: both images and segmentation model checkpoints change.

## 6. Downstream segmentation: did ranking improvements translate?

All rows below use the same 149 DDR validation images, threshold 0.5 and alpha=0.5. Values are read directly from saved downstream summaries; random Dice is the mean of the five seed results.

| Selector | Dice K=5 | Dice K=10 | Dice K=25 | Lesion sensitivity K=25 | FP/image K=25 |
|---|---:|---:|---:|---:|---:|
| Coarse-only | 0.42198 | 0.42198 | 0.42198 | 50.04% | 4.651 |
| Random | 0.42306 | 0.42475 | 0.42962 | 51.56% | 5.926 |
| Probability | 0.43145 | 0.43677 | 0.45030 | 49.92% | 4.953 |
| Uncertainty | 0.43196 | 0.44023 | 0.46122 | 49.92% | 4.725 |
| V0 | 0.42412 | 0.42532 | 0.43328 | 49.77% | 4.624 |
| V4a | 0.42638 | 0.42756 | 0.43343 | 49.33% | 4.537 |
| V4b | 0.42700 | 0.42608 | 0.43205 | 49.33% | 4.396 |
| V4c | 0.42081 | 0.42531 | 0.43106 | 49.14% | 4.369 |
| V1 | 0.42121 | 0.42132 | 0.42711 | 49.96% | 4.711 |
| V2 | 0.42511 | 0.42277 | 0.43178 | 49.41% | 4.570 |
| V3 | 0.42734 | 0.42550 | 0.43902 | 49.53% | 4.644 |
| Standalone-benefit oracle | 0.44989 | 0.46302 | 0.47716 | 60.17% | 2.913 |

V4b/V4c reduce FP/image relative to V0 and uncertainty at K=25 but do not improve lesion sensitivity or Dice. At K=10, V4b has higher lesion sensitivity than uncertainty (49.22% vs 48.71%) and fewer false positives (4.181 vs 4.430), but lower Dice (0.42608 vs 0.44023). The strongest learned Dice at K=25 among the tested MLPs is V3 (0.43902), below uncertainty (0.46122).

Three plausible explanations for the ranking–segmentation gap:

- **Objective mismatch:** removing two false positives gives benefit +2, while detecting one new lesion gives +1. Neither is directly equivalent to pixel Dice gain.
- **Overlapping patches:** two patches may independently receive credit for correcting the same lesion, but joint refinement need not provide the sum of those benefits.
- **Fusion mismatch:** the label uses standalone replacement, whereas deployment uses overlapping patch aggregation and often equal coarse/patch fusion.

The evidence is consistent with these mechanisms; their separate causal contributions were not isolated.

## 7. Final exploratory hybrid experiment

**Question:** Can uncertainty's stronger Dice be combined with the morphology-aware MLP's false-positive suppression without new training?

Use within-image normalized percentile ranks (higher means higher selection priority):

`S_j = w * rank(V4b_j) + (1-w) * rank(entropy_j)`

Test w = 0, 0.25, 0.5, 0.75, 1 at K = 5, 10, 25 and alpha=0.5. Endpoints use exact production ordering with stable input-index ties. The first smoke test exposed tiny FP32 entropy reduction differences between saved batched features and production patch-wise scoring; the corrected evaluator uses production uncertainty scores and verifies both endpoints against historical aggregates. The final run passed endpoint verification and completed all 149 images. No segmentation inference or MLP training was repeated.

| MLP weight | K | Dice | Lesion sensitivity | FP/image |
|---:|---:|---:|---:|---:|
| 0 | 5 | 0.43196 | 48.75% | 4.289 |
| 0 | 10 | 0.44023 | 48.71% | 4.430 |
| 0 | 25 | 0.46122 | 49.92% | 4.725 |
| 0.25 | 5 | 0.42399 | 48.32% | 4.114 |
| 0.25 | 10 | 0.43315 | 48.71% | 4.121 |
| 0.25 | 25 | 0.44657 | 49.92% | 4.604 |
| 0.5 | 5 | 0.42542 | 48.79% | 4.087 |
| 0.5 | 10 | 0.43162 | 48.71% | 4.101 |
| 0.5 | 25 | 0.44126 | 49.65% | 4.436 |
| 0.75 | 5 | 0.42668 | 49.33% | 4.074 |
| 0.75 | 10 | 0.42667 | 48.94% | 4.128 |
| 0.75 | 25 | 0.43449 | 49.10% | 4.309 |
| 1 | 5 | 0.42700 | 49.30% | 4.228 |
| 1 | 10 | 0.42608 | 49.22% | 4.181 |
| 1 | 25 | 0.43205 | 49.33% | 4.396 |

Key outcomes:

- Pure uncertainty has the highest Dice at every budget.
- K=5, w=0.75: Dice 0.42668 vs 0.43196, sensitivity 49.33% vs 48.75%, FP/image 4.074 vs 4.289 (about 5.0% fewer FPs than uncertainty).
- K=10, w=0.5: Dice 0.43162 vs 0.44023, equal aggregate lesion sensitivity (48.71%), FP/image 4.101 vs 4.430 (about 7.4% fewer FPs).
- Increasing learned weight generally reduces ground-truth lesion coverage, consistent with prioritizing corrections of false-positive regions rather than broad lesion coverage.

Exploratory paired bootstrap results were previously reported for the two selected configurations; because these were chosen after examining validation results, they are not confirmatory and require independent test evaluation. Recompute intervals from the original per-image records for the paper with an explicitly documented bootstrap seed, metric aggregation and selection caveat.

## 8. Conclusions and final evaluation plan

The experiments support morphology as a useful feature representation for predicting standalone refinement benefit, particularly at small budgets. The improved ranking partially generalizes but does not automatically improve final segmentation. Learned and hybrid selection offer a validation-set false-positive trade-off, while uncertainty remains the strongest Dice baseline. We should not claim overall superiority, improved clinical detection, statistical equivalence, or deployment speedups from these experiments alone.

Recommended next step: stop model development and freeze configurations before looking at held-out results. Primary proposed learned operating point: hybrid w=0.75, K=5, alpha=0.5, threshold 0.5; retain V0, V4b, random, probability, uncertainty, coarse-only and exhaustive refinement as comparison methods. Evaluate selective methods at K=5/10/25. This primary point was selected on validation and is not yet a confirmed winner. No tuning on the 225 held-out DDR test images. Report FROC, paired image-level confidence intervals and actual end-to-end runtime including feature extraction, scoring, selected patch inference and fusion. Cached evaluation time is not deployment latency.

## 9. Reproducibility index

Paths relative to the repository root (large generated files stay out of Git):

| Purpose | Path |
|---|---|
| Original labels/features | `outputs/selector/benefits_ddr_train.npz` and sidecar |
| Expanded data | `outputs/selector/benefits_ddr_train_expanded_v4.npz` and sidecar |
| Original OOF artifacts | `artifacts/oof_coarse/` (local handoff; do not commit) |
| Feature implementation | `src/selection/expanded_features.py` |
| Model and inference | `src/models/selector.py`, `src/selection/strategies.py` |
| Preflight and regeneration | `scripts/preflight_oof_feature_regeneration.py`, `scripts/regenerate_oof_features.py` |
| Training and analysis | `scripts/train_selector_variants.py`, `scripts/analyze_selector_variants.py`, `scripts/analyze_expanded_variants.py` |
| Original checkpoint | `outputs/selector/selector_best.pt` |
| V1–V3 runs | `outputs/selector_variants_20261204/` |
| V4 runs | `outputs/selector/expanded_variants/` |
| V4 training analysis | `outputs/selector/expanded_variant_analysis/` |
| Validation cache | `predictions/ddr_valid_full_20261203/` |
| Baselines | `outputs/ddr_valid_heuristic_comparison_20261204/` |
| Diagnostic and recovery | `scripts/diagnose_selector_distribution_shift.py`, `scripts/recover_selector_ranking_aggregation.py` |
| Corrected diagnostic results | `outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv` and recovery summary |
| Downstream evaluation | `scripts/compare_cached_selectors.py`, `outputs/ddr_valid_v4{a,b,c}_seed_*/summary.json` |
| Hybrid | `scripts/evaluate_cached_v4b_uncertainty_hybrid.py`, `outputs/ddr_valid_v4b_uncertainty_hybrid/` |

### Evidence and limitations of this log

Downstream tables were extracted from the actual uploaded JSON summaries (V0, heuristic runs, V1–V3 ZIPs, V4 ZIP, hybrid ZIP). Representative OOF rankings were independently recomputed from `oof_candidate_arrays.npz`. Training settings, multi-seed summaries, regeneration details and corrected DDR ranking numbers come from the team's reported implementation/recovery logs; the full corrected DDR candidate shards and training histories were not supplied for this document, so those numbers were not independently recomputed. Paths refer to reported repository locations, not files verified on the live repository. Checkpoint selection and repeated development comparisons on DDR validation make held-out testing essential. No new experiments were run to produce this log.

## Post-development evaluation links

The development history above remains unchanged. Final DDR quality and runtime results are in [final_evaluation_results.md](final_evaluation_results.md); external IDRiD results are in [external_idrid_evaluation.md](external_idrid_evaluation.md). On IDRiD, learned selection exceeds uncertainty in Dice but no tested refinement configuration exceeds coarse-only Dice. This qualifies any DDR-specific claim of selector superiority. See [frozen_test_protocol.md](frozen_test_protocol.md) for the reconstructed protocol and external extension.
