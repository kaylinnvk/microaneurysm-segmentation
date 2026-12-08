# Frozen Test Protocol — DDR and External IDRiD

**Reconstructed companion record, 8 December 2026.** The original repository protocol was not supplied; this is reconstructed from the existing DDR evaluation document, saved evaluation metadata, and team-reported commands. It is not a replacement for the original timestamped preregistration. Preserve the original Git version if available.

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


## Evaluation rules

Use all eight methods: coarse-only, exhaustive equal fusion, random, probability, uncertainty, V0, V4b and hybrid. Include exhaustive replacement as a diagnostic. Use identical candidate geometry, stable tie ordering and frozen checkpoints. Report pooled Dice, precision, recall, one-to-one 8-connected lesion sensitivity and FP/image, candidate fractions and coverage. Full FROC sweeps are for baseline configurations only; selective methods have fixed-threshold operating points. Do not select thresholds or weights from test results. Primary DDR comparison is hybrid K=5 versus uncertainty K=5; other comparisons are secondary.

## External extension

IDRiD test: 27 official images (IDs 55–81), no training split usage in this workflow. Preserve DDR checkpoints, K=5/10/25, five random seeds, alpha=.5, threshold=.5 and hybrid weight=.75. Baseline alpha=0/.5/1; threshold sweep .05,.1,.2,.3,.4,.5,.6,.7,.8,.9 for descriptive FROC only. Audit reported masks are binary and loader uses mask >0. Legacy IDRiD experiments exist; independent model-selection status requires teammate confirmation. External evaluation was added after DDR test evaluation; do not present it as originally preregistered.

## Runtime methodology

DDR only: 225 images, 32 configurations, RTX 2080 Ti, four CPU threads, patch batch size 8, three warm-up images. Independent uncached inference with CUDA synchronization; load images and models outside timed regions. Include coarse inference/restoration, candidate generation, feature extraction/scoring, selected patch inference, reconstruction and fusion where applicable. Coarse-only skips patch operations. Exclude metrics, disk I/O and logging. Report mean, median, SD, P95 and speedup against exhaustive. Preserve session metadata; do not mix incompatible runs.

## Execution and reproducibility

Use `scripts/cache_baseline_predictions.py` (estimate-only first), `scripts/analyze_prediction_cache.py` (explicit fusion alphas), `scripts/compare_cached_selectors.py` (frozen selector settings), and `scripts/benchmark_frozen_selectors.py` (DDR only). Use separate output directories per dataset and configuration. Cache builder reuses validated records; cached comparison/analysis resume requires identical configuration and `--resume`. Use the corrected runtime v2 outputs only. NumPy 1.x checkpoint compatibility uses process-local aliases for trusted checkpoints via `src/numpy_checkpoint_compat.py`; do not change checkpoint contents or packages. Verify hashes, split IDs, counts and available storage before running.

See [DDR results](final_evaluation_results.md) and [external results](external_idrid_evaluation.md) for source maps and numerical outcomes. No new runs are required.
