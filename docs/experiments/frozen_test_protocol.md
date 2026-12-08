# Frozen DDR held-out test protocol

This is the final, pre-registered DDR test protocol.  Test outputs must not be
used to select a model, weight, budget, threshold, or checkpoint.

## Split and frozen artifacts

The DDR test manifest is `data/splits/ddr/test.csv`: 225 images.  It has zero
image-ID overlap with DDR train (383) or validation (149).

| Artifact | Path | SHA-256 |
|---|---|---|
| Coarse U-Net | `outputs/coarse_unet/final_checkpoints/best_dice.pt` | `89d320ff0d34772bb71574dc724be859b05476539679c8d0e058729270394c7c` |
| Patch U-Net | `outputs/patch_unet/best.pt` | `e143ce201aed5e7d873e661f5b35dcfc49219315f7c6c90555e76b5363cd6fb3` |
| V0 selector | `outputs/selector/selector_best.pt` | `39890fbafde6e7ce0e93bb91711c25668246003974902138af6b9f558f96309e` |
| V4b selector, seed 43 | `outputs/selector/expanded_variants/v4b/seed_43/best.pt` | `1c434242604f3f8f8d1d9fef15b0c446cb386dfe8616d5f2e0807d0844332ae6` |

The segmentation hashes match all completed V4 validation summaries.  The V0
hash matches `outputs/mlp_target_results/summary.json`; the V4b hash matches
`outputs/ddr_valid_v4b_seed_43/summary.json`.

## Methods and fixed settings

- Coarse-only and exhaustive patch refinement.
- Random (seeds `42, 123, 456, 789, 2026`), probability, and uncertainty.
- V0 learned selector, V4b seed 43, and V4b/uncertainty hybrid.
- Selective budgets: K=5, 10, 25; alpha=.5; threshold=.5; native 256x256
  patches; stride 128; uniform overlap aggregation.
- Hybrid: within-image average percentile ranks, stable input-order ties,
  `w=.75` MLP and `.25` uncertainty.  Its primary operating point is K=5.

Hybrid endpoints call the production selectors exactly.  Intermediate weights
use production-expanded V4b features, production binary entropy, and stable
descending composite rank.  It has no dependency on validation shards or
ground truth.

## Outputs and interpretation

Report pooled Dice, pixel precision, pixel recall/sensitivity, lesion
sensitivity, FP/image, selected patch count, candidate fraction, lesion
coverage, and selected-region overlap.  Cache-only comparison time is not a
deployment latency.  The separate uncached benchmark includes coarse forward
pass, feature extraction, selector scoring, selected Patch U-Net inference,
and fusion with CUDA synchronization.

`analyze_prediction_cache.py` produces full threshold-sweep PR/FROC curves for
coarse and exhaustive baselines.  Fixed-threshold selective methods report a
single FROC operating point (lesion sensitivity, FP/image); a selector-wide
threshold sweep is intentionally not part of this frozen protocol.

## AIStation compatibility, logs, and resume

Before loading trusted frozen checkpoints on NumPy 1.x, the shared checkpoint
loader installs process-local `numpy._core` aliases for NumPy-2-pickled
internals.  NumPy 2 is unchanged.  It does not alter checkpoint bytes,
dependencies, architectures, or inference semantics.

Run long jobs with `python -u ... > output.log 2>&1` (or `nohup`).  Cache
generation validates and reuses complete records on restart.  Cached analysis
and selector comparison use configuration-bound JSON state and reject a
mismatch on `--resume`.  Cache generation reports storage estimates, periodic
image/patch progress, elapsed/average/ETA, cumulative written bytes, and GPU
peak memory.  Cached analysis and comparison already write `analysis.log` and
resumable per-image state.  The uncached benchmark writes a configuration-bound
progress JSON but its timing excludes metrics/checkpoint writes; use it only
for deployment latency, never cached-analysis elapsed time.
