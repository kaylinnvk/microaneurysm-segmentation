# Frozen-result reproduction guide

This guide preserves the detailed commands for inspecting or reproducing the reported frozen results. It does not authorize retraining, test-set tuning, or changes to the frozen protocol.

## What a fresh clone contains

A clone contains source code, split manifests, configurations, documentation, and small tracked figures. It does not contain licensed DDR/IDRiD images, checkpoint binaries, prediction caches, or saved outputs. Restore external files only to the paths described in the [artifact backup manifest](report/artifact_backup_manifest.md); do not add them to Git.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

Install the platform-appropriate PyTorch build separately. Place permitted raw data under `data/raw/`, and validate the layout without regenerating split manifests:

```bash
python -m src.data_processing.validation
```

## Prepare a DDR prediction cache

GPU inference requires raw data plus the frozen Coarse U-Net and Patch U-Net checkpoints. The following setup-only command validates paths and estimates cache storage without inference:

```bash
python scripts/cache_baseline_predictions.py \
  --coarse-checkpoint outputs/coarse_unet/final_checkpoints/best_dice.pt \
  --patch-checkpoint outputs/patch_unet/best.pt \
  --dataset-root data/raw --dataset ddr --split test \
  --output-dir predictions/ddr_test_final_frozen --device cuda \
  --patch-size 256 --stride 128 --estimate-only
```

## Evaluate frozen cached selectors

All cached runs use 256-pixel patches, stride 128, uniform overlap aggregation, fusion weight 0.5, threshold 0.5, and budgets 5, 10, and 25. The `learned` selector uses whichever checkpoint is supplied.

### V0, plus heuristic baselines

```bash
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_test_final_frozen \
  --output-dir outputs/ddr_test_frozen_v0_reproduction \
  --patch-size 256 --budgets 5 10 25 --fusion-alphas 0.5 \
  --threshold 0.5 --overlap-weight uniform \
  --selectors random probability uncertainty learned \
  --selector-checkpoint outputs/selector/selector_best.pt \
  --random-seeds 42 123 456 789 2026
```

### V4b and hybrid

```bash
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_test_final_frozen \
  --output-dir outputs/ddr_test_frozen_v4b_hybrid_reproduction \
  --patch-size 256 --budgets 5 10 25 --fusion-alphas 0.5 \
  --threshold 0.5 --overlap-weight uniform \
  --selectors random probability uncertainty learned hybrid \
  --selector-checkpoint outputs/selector/expanded_variants/v4b/seed_43/best.pt \
  --hybrid-mlp-weight 0.75 --random-seeds 42 123 456 789 2026
```

The benchmark script measures uncached DDR end-to-end runtime separately. Do not infer runtime from a cached evaluation:

```bash
python scripts/benchmark_frozen_selectors.py --help
```

## Figures and qualitative reconstruction

Figure generation reads saved outputs and does not run inference:

```bash
python scripts/generate_final_figures.py
```

Qualitative reconstruction additionally needs selected prediction-cache records, original RGB images, and V0/V4b checkpoints:

```bash
python scripts/generate_qualitative_figures.py \
  --ddr-cache predictions/ddr_test_final_frozen \
  --idrid-cache predictions/idrid_test_frozen_cache \
  --output-dir outputs/final_figures/qualitative

python scripts/generate_paper_qualitative_composites.py
```

The authoritative interpretations and numerical tables are the [frozen DDR evaluation](final_evaluation_results.md), [external IDRiD evaluation](external_idrid_evaluation.md), and [frozen protocol](frozen_test_protocol.md).
