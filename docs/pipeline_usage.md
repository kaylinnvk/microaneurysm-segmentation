# Baseline integration pipeline (historical/development)

> **Superseded for final reporting.** This guide preserves the original
> baseline-integration and development workflow, including examples with
> budgets 50/100/200. Final DDA4220 results instead use the frozen
> K=5/10/25 protocol in [frozen_test_protocol.md](frozen_test_protocol.md),
> [final_evaluation_results.md](final_evaluation_results.md), and
> [external_idrid_evaluation.md](external_idrid_evaluation.md). Do not use
> these historical commands to choose or extend final configurations.

## Setup and required artifacts

Run commands from the repository root after installing the project as described
in the [README](../README.md). Raw datasets must be laid out according to
`configs/data.yaml` and split manifests under `data/splits/`.

The baseline integration runner expects trusted local checkpoints:

- Coarse U-Net: training payload containing `model`, `settings.model`, and
  `settings.image_size`; for example
  `outputs/coarse_unet/final_checkpoints/best_dice.pt`.
- Patch U-Net: payload containing `model_state_dict`, `model_config`, and
  `config`; for example `outputs/patch_unet/best.pt`.

Only Patch U-Net checkpoints with `config.preprocessing == "baseline"` are
supported. The integration path crops original-resolution RGB images, so
paper-preprocessed checkpoints are rejected rather than mixing coordinate
systems. Requested patch size and stride must match the Patch U-Net checkpoint
contract (the current baseline is 256/128).

## Run one image

Both models are loaded in evaluation mode by the executable runner. Callers of
`src.pipeline.run_pipeline()` directly must themselves call `model.eval()`.

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py `
  --coarse-checkpoint outputs\coarse_unet\final_checkpoints\best_dice.pt `
  --patch-checkpoint outputs\patch_unet\best.pt `
  --dataset ddr --dataset-root . --split valid `
  --selection-strategy probability --budget 50 --threshold 0.5 `
  --max-images 1 --device auto --output-dir outputs\pipeline
```

Use `--budget 0` for the coarse-only reference. Use
`--no-save-predictions` to retain metrics and metadata while omitting large
probability tensors.

## Run a comparison sweep

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py `
  --coarse-checkpoint outputs\coarse_unet\final_checkpoints\best_dice.pt `
  --patch-checkpoint outputs\patch_unet\best.pt `
  --dataset ddr --dataset-root . --split valid `
  --strategies probability uncertainty random `
  --budgets 50 100 200 --random-seeds 42 43 44 `
  --threshold 0.5 --max-images 1 --device auto `
  --include-exhaustive --output-dir outputs\experiments
```

Sweeps default to metrics-only runs. Add `--save-predictions` to save each
probability map. Exhaustive refinement means running the Patch U-Net on every
candidate patch and overlap-merging the results; it is not a full-image Patch
U-Net forward pass.

## Outputs

A single run directory contains:

- `status.json`: atomically updated `running`, `complete`, or `failed` status.
- `run.json`: configuration, provenance, selected coordinates, effective
  per-image random seeds, and per-image timing.
- `metrics.json`: coarse-only/refined aggregate metrics and timing totals.
- `per_image_metrics.csv`: per-image metrics, selected-patch counts, and
  timing.
- `prediction_*.pt`: optional coarse/final probabilities and thresholded masks.

An experiment directory contains `experiment.json`, `comparison.csv`,
`random_seed_summary.csv`, `failures.json`, and its individual run directories.
Failed or incomplete runs are retained for diagnosis but excluded from random
seed aggregates.

## Methodology and limitations

All methods in a sweep share paired image IDs, candidate grids, checkpoints,
preprocessing, geometry, and threshold. Ground-truth masks are used only after
selection for evaluation. Metrics use pooled original-resolution pixel Dice,
8-connected lesion matching, and unmatched-component false positives per
image, through `SegmentationMetricsAccumulator`.

Choose thresholds on DDR validation only; do not tune them on DDR test or
IDRiD. The legacy `scripts/evaluate_coarse.py` uses `>` while integrated
metrics use `>=`, so their thresholded results are not directly interchangeable.

Random selection derives each image seed as the first eight big-endian bytes of
SHA-256 over `experiment_seed + NUL + image_id`. This is stable across Python
processes; a larger budget takes a longer prefix of the same shuffled candidate
order.

Pipeline inference timing includes coarse inference, restoration, candidate
generation/scoring, patch extraction, Patch U-Net inference, and merging. It
excludes metrics and artifact writing. CUDA devices are synchronized immediately
before and after that measured section. CUDA timing has not yet been empirically
validated on GPU hardware.

The learned MLP selector is pending. When added, it must implement the existing
selector callable:

```python
selected = selector(original_coarse_probs, coordinates, patch_size, budget)
```

It receives `[1,H,W]` original-resolution coarse probabilities and distinct
integer `(x,y)` candidate coordinates, and must return up to `budget` unique
coordinates from that list without accessing ground-truth masks.
