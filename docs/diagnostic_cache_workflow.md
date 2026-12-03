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

Adjust the paths, CUDA device, and batch size for the cluster. No scheduler is assumed. Copy the cache with a checksum-preserving tool such as `rsync -a --checksum /path/ddr_valid_cache/ local/path/`; then run the analysis command locally because analysis never loads models.

The inference command measures free space before work and stops if its conservative uncompressed estimate does not fit. Estimate: four FP32 full-resolution arrays per image (coarse, reconstructed patch, target, coverage) require `16 * H * W` bytes, plus `4 * number_of_patches * patch_size²` bytes for individual patch outputs. For 149 images at 2048×2048 and a 256/128 grid this is about 18 GiB before serialization overhead; provision at least 30 GiB. GPU memory is model-, resolution-, and batch-size-dependent; begin with batch size 1 and raise it after observing the recorded peak allocation. These are planning estimates, not results.

No local CPU smoke run was performed: only test-generated temporary checkpoints were present, not the frozen real checkpoints/data. Remaining real-inference work: generate all 149 cache records on the GPU cluster, run cache analysis (including alternate fusion/weight/budget experiments), inspect plots, and report only those real validation metrics. Synthetic unit-test outcomes must not be reported as DDR results.
