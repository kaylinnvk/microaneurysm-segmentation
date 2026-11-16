# Coarse U-Net usage

Run commands from the repository root after installing the project
with `python -m pip install -e ".[dev]"`.

Checkpoint weights and generated outputs are stored outside Git.
Download the coarse checkpoint from the team's shared storage.

## Train from scratch

```bash
python -u -m src.training.train_coarse_unet --epochs 50 --batch-size 2 --workers 2 --positive-weight 100
```

This uses the existing configuration files, DDR split manifests,
and dataset loader. The default augmentation policy is `none`.

## Resume training

Use `last.pt` from a run created by the current trainer.
Keep the same code and settings; only the total epoch count may change.

```bash
python -u -m src.training.train_coarse_unet --epochs 50 --batch-size 2 --workers 2 --positive-weight 100 --resume PATH/TO/last.pt
```

## Original-resolution pixel evaluation

```bash
python -u scripts/evaluate_coarse.py --checkpoint PATH/TO/best_dice.pt
```

Use `--limit 1 --thresholds 0.5` for a short functional check.
Partial evaluations must not be reported as full validation results.

## Lesion-level evaluation

Supply the team's trusted metrics implementation explicitly:

```bash
python -u scripts/evaluate_coarse_lesions.py --checkpoint PATH/TO/best_dice.pt --metrics-file PATH/TO/metrics.py --thresholds 0.1 0.3 0.5 0.7 0.9
```

The supplied module must expose `SegmentationMetricsAccumulator`.
Use the same reviewed implementation for comparisons with the patch model.
The implementation used for the reported baseline applies 8-connected
components, any-pixel overlap, and maximum-cardinality one-to-one matching.

The evaluator saves a copy and SHA-256 fingerprint of the supplied module.
It is not bundled with this branch; obtain the matching version from
the team or the checkpoint handoff package's lesion-validation directory.

Use `--limit 1 --thresholds 0.5` for a short functional check.

The pixel evaluator uses `>` while the supplied lesion metrics use `>=`.
Their empty-mask conventions also differ; consult the saved summaries
and metric implementation when interpreting results.

## Visualize predictions

```bash
python -u scripts/visualize_coarse.py --checkpoint PATH/TO/best_dice.pt --limit 3 --threshold 0.5
```

## Plot training history

```bash
python -u scripts/plot_coarse_history.py --run PATH/TO/TRAINING_RUN
```

## Tests

```bash
python -m pytest -q
```

## Checkpoints

- `best_dice.pt`: highest resized validation Dice.
- `best.pt`: lowest validation loss.
- `last.pt`: latest completed epoch for resuming.

Checkpoints contain weights under `model` and architecture arguments
under `settings.model`. Use the matching model implementation.
Load only trusted checkpoints.

The selected baseline is epoch 31 from the completed 50-epoch run.
See `docs/coarse_unet_results.md` for its validation results and limitations.

These evaluation tools currently use DDR validation data.
DDR test and IDRiD evaluation are separate, pending team coordination.