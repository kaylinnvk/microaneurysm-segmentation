# Frozen-baseline cache workflow

`scripts/cache_baseline_predictions.py` is the Phase B portable inference entry point. It loads frozen checkpoints, checks their SHA-256 digests in cache provenance, writes unthresholded original-resolution tensors per image, and resumes only records whose metadata and geometry validate. It does not alter checkpoints, OOF caches, or training outputs.

Expected cache layout:

```
predictions/ddr_valid/run.json
predictions/ddr_valid/images/<image_id>.pt
```

Each record contains FP32 `coarse_probs`, exhaustive reconstructed `patch_probs`, required FP32 individual patch probabilities, coordinates, target mask, overlap coverage, runtime, and (on CUDA) peak memory. `run.json` binds every record to checkpoint hashes, model configurations, epoch identifiers, preprocessing, geometry, split-manifest hash, threshold, and FP32 inference precision. Writes are atomic; malformed, stale, incomplete, or corrupted records are recomputed.

On the cluster (activate the project environment first):

```powershell
# One-image GPU smoke test (does not modify checkpoints or OOF caches).
python scripts/cache_baseline_predictions.py --coarse-checkpoint /path/coarse_epoch49.pt --patch-checkpoint /path/patch_epoch40.pt --dataset-root /path/microaneurysm-segmentation --output-dir /path/ddr_valid_smoke --dataset ddr --split valid --device cuda --patch-batch-size 1 --max-images 1 --expected-coarse-epoch 49 --expected-patch-epoch 40

# Full validation inference. Increase batch size only after the smoke test.
python scripts/cache_baseline_predictions.py --coarse-checkpoint /path/coarse_epoch49.pt --patch-checkpoint /path/patch_epoch40.pt --dataset-root /path/microaneurysm-segmentation --output-dir /path/ddr_valid_cache --dataset ddr --split valid --device cuda --patch-batch-size 8 --expected-coarse-epoch 49 --expected-patch-epoch 40

# Cached-only analysis (no model or dataset access).
python scripts/analyze_prediction_cache.py --cache-dir /path/ddr_valid_cache --output-dir /path/ddr_valid_analysis --patch-size 256 --overlap-weight hann --fusion-alpha 0.5 --oracle-budgets 0 25 50 100
```

`--oracle-budgets` uses absolute patch counts, not percentages. It runs the
greedy marginal-positive-coverage oracle. `--dice-oracle-budgets` also uses
absolute counts and runs the separate greedy Dice-gain oracle using cached
patch predictions, the selected overlap rule, and fusion alpha. Neither oracle
is deployable or globally optimal.

## CPU-only streamed diagnostics

`analyze_prediction_cache.py` loads and releases one cache record at a time;
it never loads a model or modifies the cache. It writes immediately flushed
terminal/file logs to `analysis.log`, atomic per-image intermediate records,
and `analysis_state.json`. The latter includes the cache provenance and every
analysis option; `--resume` refuses any mismatch rather than silently mixing
experiments. `--force-recompute` starts a new analysis in an existing output
directory. The process should therefore use memory roughly proportional to the
largest record (plus the current oracle workspace), rather than the full cache.

For a CPU-only AIStation checkout at `/124040033/microaneurysm-segmentation`:

```bash
cd /124040033/microaneurysm-segmentation
python scripts/analyze_prediction_cache.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_analysis_cpu_smoke_20261204 \
  --patch-size 256 --max-images 2 --threads 3 --progress-every 1
```

Run the unified coarse/patch baseline comparisons (alpha 0 is coarse-only and
alpha 1 is exhaustive patch-only) in a new directory:

```bash
python scripts/analyze_prediction_cache.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_analysis_unified_cpu_20261204 \
  --patch-size 256 --threads 3 --progress-every 5 \
  --fusion-alphas 0 1 --overlap-weights uniform
```

Run uniform fusion configurations in one cache pass:

```bash
python scripts/analyze_prediction_cache.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_analysis_fusion_cpu_20261204 \
  --patch-size 256 --threads 3 --progress-every 5 \
  --fusion-alphas 0 0.25 0.5 0.75 1 --overlap-weights uniform
```

Oracle smoke benchmark (the Dice-gain oracle remains intentionally expensive):

```bash
python scripts/analyze_prediction_cache.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_analysis_oracle_smoke_20261204 \
  --patch-size 256 --threads 3 --max-images 2 --progress-every 1 \
  --oracle-budgets 0 5 10 25 --dice-oracle-budgets 0 5 10 25
```

For a full resumable oracle run, omit `--max-images`; after an interruption,
rerun the *identical* command with `--resume`. Per-image oracle JSON files are
reused. Use `--force-recompute` only when deliberately replacing an output.

Oracle outputs are configuration-scoped. `oracle_budget.csv` and
`dice_gain_oracle_budget.csv` contain `configuration`, `fusion_alpha`,
`overlap_weight`, `requested_budget`, and aggregate/mean actual selected patch
counts in addition to the pooled metrics. Per-image checkpoints live under
`intermediate/oracle_<objective>/<configuration>/`; incompatible checkpoints
are rejected. The matching `*_performance_vs_budget.png` figures compare
pooled Dice across configurations.

Adjust the paths, CUDA device, and batch size for the cluster. No scheduler is assumed. Copy the cache with a checksum-preserving tool such as `rsync -a --checksum /path/ddr_valid_cache/ local/path/`; then run the analysis command locally because analysis never loads models.

## Deployable selector comparison

### Learned MLP and original-target oracle

The selector comparison also accepts `learned`, which loads the production
selector checkpoint and ranks only from cached coarse probabilities and the
candidate grid.  It does not use ground truth or Patch U-Net probabilities
until after ranking.  Its checkpoint SHA-256, feature ordering and model
configuration are bound into resume provenance.

`original-benefit-oracle` is different: it ranks using the exact standalone
lesion-benefit definition used for selector target generation.  It reads ground
truth and individual cached Patch U-Net predictions, so it is diagnostic-only,
not deployable.  Both selectors report selected-patch overlap and union area.

```bash
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_mlp_target_diagnostics \
  --patch-size 256 --budgets 0 5 10 25 --fusion-alphas 0.5 1.0 \
  --selectors learned original-benefit-oracle \
  --selector-checkpoint outputs/selector/selector_best.pt --threads 4
```

For OOF target and ranking diagnostics (no segmentation inference or label
generation), run:

```bash
python scripts/diagnose_selector_oof.py \
  --npz outputs/selector/benefits_ddr_train.npz \
  --metadata outputs/selector/benefits_ddr_train.npz.json \
  --selector-checkpoint outputs/selector/selector_best.pt \
  --output-dir outputs/selector_oof_diagnostics
```

`scripts/compare_cached_selectors.py` evaluates the existing production
selectors without loading either model. Random selection uses the same
per-image SHA-256-derived seed as `run_pipeline.py`, then takes nested prefixes
of a shuffled candidate list. Probability selection ranks descending patch
maximum of the coarse probability map. Uncertainty selection ranks descending
mean binary entropy of the coarse probabilities. Python's stable sort keeps
candidate-grid order for equal scores. Patch U-Net cache entries are indexed
only after ranking.

The script streams one record at a time and writes each image's all-selector,
all-budget result atomically under `intermediate/images/`. Its `resume_state.json`
binds cache provenance, selector definitions, image subset, budgets, seeds,
threshold, fusion alphas, and overlap weighting; `--resume` rejects a mismatch.
`heuristic_selector_comparison.csv` has pooled metrics, while per-image JSON
contains accumulator counts and selected indices for paired analyses.
The cache currently has no FOV mask, so `retinal_area_coverage` is explicitly
the selected-patch union divided by the full cached image area (not an inferred
retinal-FOV measurement).

Cached tensors may be `[H,W]` or `[1,H,W]`. The selector comparison converts
both through the same validated cache helper used by baseline/oracle analysis;
all OpenCV component masks are then binary, C-contiguous `uint8` `[H,W]` arrays.

```bash
cd /124040033/microaneurysm-segmentation
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_heuristic_smoke_20261204 \
  --patch-size 256 --max-images 2 --threads 4 --progress-every 1

python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_heuristic_comparison_20261204 \
  --patch-size 256 --budgets 0 5 10 25 --fusion-alphas 0.5 1.0 \
  --random-seeds 42 123 456 789 2026 --threads 4 --progress-every 5

# Optional, not part of the standard run.
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_heuristic_extended_20261204 \
  --patch-size 256 --budgets 0 5 10 25 50 100 --fusion-alphas 0.5 1.0 \
  --random-seeds 42 123 456 789 2026 --threads 4 --progress-every 5

# Restart an interrupted standard run with precisely the same options.
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_valid_full_20261203 \
  --output-dir outputs/ddr_valid_heuristic_comparison_20261204 \
  --patch-size 256 --budgets 0 5 10 25 --fusion-alphas 0.5 1.0 \
  --random-seeds 42 123 456 789 2026 --threads 4 --progress-every 5 --resume
```

For read-only consolidated plots (oracle curves are dashed), pass the existing
output CSVs:

```bash
python scripts/plot_selector_comparison.py \
  --heuristics outputs/ddr_valid_heuristic_comparison_20261204/heuristic_selector_comparison.csv \
  --coverage-oracle outputs/ddr_valid_oracle_comparison_full/oracle_budget.csv outputs/ddr_valid_oracle_alpha1_recovered_20261204/oracle_budget.csv \
  --dice-gain-oracle outputs/ddr_valid_oracle_comparison_full/dice_gain_oracle_budget.csv outputs/ddr_valid_oracle_alpha1_recovered_20261204/dice_gain_oracle_budget.csv \
  --output-dir outputs/ddr_valid_selector_plots_20261204
```

Background execution: `nohup python scripts/compare_cached_selectors.py ... >
outputs/ddr_valid_heuristic_comparison_20261204/nohup.log 2>&1 &`; monitor with
`tail -f outputs/ddr_valid_heuristic_comparison_20261204/analysis.log`.

The inference command measures free space before work and stops if its conservative uncompressed estimate does not fit. Estimate: four FP32 full-resolution arrays per image (coarse, reconstructed patch, target, coverage) require `16 * H * W` bytes, plus `4 * number_of_patches * patch_size²` bytes for individual patch outputs. For 149 images at 2048×2048 and a 256/128 grid this is about 18 GiB before serialization overhead; provision at least 30 GiB. GPU memory is model-, resolution-, and batch-size-dependent; begin with batch size 1 and raise it after observing the recorded peak allocation. These are planning estimates, not results.

No local CPU smoke run was performed: only test-generated temporary checkpoints were present, not the frozen real checkpoints/data. Remaining real-inference work: generate all 149 cache records on the GPU cluster, run cache analysis (including alternate fusion/weight/budget experiments), inspect plots, and report only those real validation metrics. Synthetic unit-test outcomes must not be reported as DDR results.
