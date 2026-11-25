# Coarse U-Net usage

Use VS Code on Windows for development, review and lightweight CPU tests.
Run commands from the repository root. In a VS Code terminal opened with the
selected interpreter, verify which Python and PyTorch are active.

```powershell
python -c "import sys, torch; print(sys.executable, torch.__version__)"
python -m pytest -q tests/test_coarse_training.py tests/test_augmentation.py tests/test_datasets.py
```

Once the reviewed changes are on GitHub on `feature/coarse-unet`, pull that
branch into the existing AIStation checkout. The commands below use its
prepared CUDA environment and DDR dataset. All four comparison runs initialize
fresh weights. Historical checkpoints and generated outputs stay outside Git.

## Coarse baseline and experiment settings

Running `python -u -m src.training.train_coarse_unet` starts a fresh baseline
in a timestamped directory under `outputs/`. The coarse default is batch size
2, matching the explicit override in the historical run. The shared training
configuration specifies 8. Other coarse settings are 1024×1024 inputs, base
width 16, seed 42, AdamW (LR 1e-4, weight decay 1e-4), 2 workers, CUDA AMP
when available, and 50 epochs. Both interventions default to `none`.

| Option | Behaviour |
|---|---|
| `--augmentation geometric` | DDR training only. After resize and padding, apply horizontal flip, vertical flip and random quarter-turn in that order, each with probability 0.5. The rotation draws from 0°, 90°, 180° and 270°. RGB, lesion mask and validity mask share the same pixel permutation. |
| `--scheduler plateau` | Step ReduceLROnPlateau once after each validation epoch. Maximize pooled resized validation Dice at logit ≥ 0, excluding padding. Any strict increase counts (absolute threshold 0). After 6 consecutive epochs without improvement (patience 5), multiply LR by 0.5, down to 1e-6. Both scheduled runs use this policy. |
| `--scheduler plateau-loss` | Step ReduceLROnPlateau after validation using the mean validation loss in min mode. Every strict decrease counts (absolute threshold 0). The factor (0.5), patience (5), minimum LR (1e-6), and starting epoch match `plateau`. |
| `--output-dir DIR` | Create this exact new directory. An existing directory causes an error. Relative paths start at the repository root. |

The loss remains the per-image mean of positive-weighted BCE (weight 100)
plus soft Dice, with padding excluded from both terms. The validation
diagnostic pools thresholded pixel counts across images. Strict improvements
select checkpoints, so ties keep the earliest epoch.

**Historical comparison.** The baseline report records epoch 31 at resized
Dice 0.4024 and original-resolution Dice 0.3969 at threshold 0.5 on 149 DDR
validation images. It also records 10 skipped AMP updates. The current
trainer unscales before norm clipping at 1 and lets GradScaler reset its
growth counter on overflow. The historical trainer halved the scale manually.
Future scale values and skipped-update timing can therefore differ even with
both experiment options off. Training statistics include all forwarded images
and record successful and skipped updates separately. An epoch with zero
updates stops before validation or checkpoint selection.

Use the fresh baseline as the control for measuring the effect of augmentation
and scheduling under the current AMP implementation. Keep the historical
baseline as the reference for the original implementation.

## AIStation commands

Run these Bash blocks in the AIStation checkout with the project environment
active. Compare the printed commit with the reviewed GitHub commit. The
preflight checks the augmentation imports and CUDA availability before the
smoke test.

```bash
set -e
git switch feature/coarse-unet
git pull --ff-only origin feature/coarse-unet
git rev-parse HEAD
python -c 'import albumentations, cv2, torch; assert torch.cuda.is_available(), "CUDA required for these runs"; print(torch.__version__, torch.cuda.get_device_name())'
train=(python -u -m src.training.train_coarse_unet --batch-size 2 --workers 2 --positive-weight 100)

# One short combined trial and one original-resolution validation image
"${train[@]}" --epochs 1 --max-batches 8 --augmentation geometric --scheduler plateau --output-dir outputs/coarse_smoke_combined
python -u -m scripts.evaluate_coarse --checkpoint outputs/coarse_smoke_combined/best_dice.pt --limit 1 --thresholds 0.5
```

After the smoke test passes, start the four independent runs in the same
shell. They share the same settings and 50-epoch budget, with only the
augmentation policy, scheduler and output directory varied.

```bash
"${train[@]}" --epochs 50 --augmentation none --scheduler none --output-dir outputs/coarse_baseline_fresh
"${train[@]}" --epochs 50 --augmentation geometric --scheduler none --output-dir outputs/coarse_augmentation
"${train[@]}" --epochs 50 --augmentation none --scheduler plateau --output-dir outputs/coarse_scheduler
"${train[@]}" --epochs 50 --augmentation geometric --scheduler plateau --output-dir outputs/coarse_combined
```

Evaluate the Dice-selected checkpoint from each run on all DDR validation
images. For the lesion evaluation, set `METRICS_FILE` to the trusted
`metrics_used.py` from the historical lesion-validation handoff.

```bash
for run in coarse_baseline_fresh coarse_augmentation coarse_scheduler coarse_combined; do
  python -u -m scripts.evaluate_coarse --checkpoint "outputs/$run/best_dice.pt" --thresholds 0.1 0.3 0.5 0.7 0.9
done

for run in coarse_baseline_fresh coarse_augmentation coarse_scheduler coarse_combined; do
  python -u -m scripts.evaluate_coarse_lesions --checkpoint "outputs/$run/best_dice.pt" --metrics-file "${METRICS_FILE:?Set METRICS_FILE to the baseline metrics_used.py}" --thresholds 0.1 0.3 0.5 0.7 0.9
done
```

Each evaluator creates a new results directory under its run. The original
mask comes from the same source sample as the coarse input. Evaluation uses
FP32 inference, crops the padding and bilinearly restores sigmoid probabilities
before thresholding. Use the same evaluator and threshold rule as the reference
result. The historical table includes metrics from the team's lesion evaluator.

## Follow-up with geometric augmentation and loss scheduling

The original combined run first reduced LR after epoch 7, during its initial
zero-Dice period. Epoch 1 established the scheduler's best so far, and six
more epochs without an increase exhausted its patience. Early reductions are
one hypothesis for the poorer result. Loss can improve while thresholded
Dice remains zero, so this follow-up changes the monitor to loss and keeps
the schedule active from epoch 1. Use `best_dice.pt` for all comparisons.

Run the smoke test in the updated AIStation checkout with its CUDA environment
active. Check that the trainer logs `AMP: True` and both LR values. One epoch
checks that the policy runs and saves a checkpoint. The local tests cover the
reduction and resume behavior across multiple epochs.

```bash
set -e
python -c 'import albumentations, cv2, torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.__version__, torch.cuda.get_device_name())'
python -u -m src.training.train_coarse_unet \
  --epochs 1 --max-batches 8 --batch-size 2 --workers 2 --positive-weight 100 \
  --augmentation geometric --scheduler plateau-loss \
  --output-dir outputs/coarse_smoke_geometric_plateau_loss
python -u -m scripts.evaluate_coarse \
  --checkpoint outputs/coarse_smoke_geometric_plateau_loss/best_dice.pt \
  --limit 1 --thresholds 0.5
```

After the smoke test passes, start the follow-up from fresh weights.

```bash
python -u -m src.training.train_coarse_unet \
  --epochs 50 --batch-size 2 --workers 2 --positive-weight 100 \
  --augmentation geometric --scheduler plateau-loss \
  --output-dir outputs/coarse_geometric_plateau_loss
python -u -m scripts.evaluate_coarse \
  --checkpoint outputs/coarse_geometric_plateau_loss/best_dice.pt \
  --thresholds 0.5 0.7
```

Compare the three augmentation runs on DDR validation. Augmentation-only
measures the effect of adding loss scheduling. The original combined run
measures the effect of changing the scheduler monitor. Line up the first LR
drop, LR at the selected checkpoint, and validation loss and Dice curves.
Compare best resized Dice and original-resolution pooled pixel Dice at the
shared threshold of 0.5. Report 0.7 separately as a threshold diagnostic.

| Geometric augmentation run | Best resized Dice (epoch) | Original Dice at 0.5 |
|---|---:|---:|
| No scheduler | 0.4308 (40) | 0.4313 |
| Original Dice scheduler | 0.2405 (15) | 0.2426 |
| Follow-up loss scheduler | Pending | Pending |

These are single-seed comparisons. Keep DDR test and IDRiD out of tuning.

## Resume training

Keep the whole run directory when moving a run, since a best checkpoint can
come from an earlier epoch than `last.pt`. Resume at an epoch boundary with the
original experiment flags. To finish an interrupted combined run, run

```bash
python -u -m src.training.train_coarse_unet --epochs 50 --augmentation geometric --scheduler plateau --resume outputs/coarse_combined/last.pt
```

The trainer restores weights, AdamW, scheduler, AMP scaler, history, best
scores and Python, NumPy, PyTorch CPU and CUDA random states. Loader order and
transform RNGs are recreated from seed, epoch, split and worker seed. A partial
epoch is replayed from the last completed checkpoint. Reproducibility depends
on using the same software and hardware. The trainer checks resolved settings,
package versions and code/config/manifest hashes before writing into the run.
If a write was interrupted after saving `last.pt`, resuming republishes that
epoch's selected best files and history. This also works at the final epoch.
The total epoch budget can change. Checkpoints from the preceding format-4
trainer on commit `1c0a1f4` retain their recorded `none` or Dice-based
`plateau` policy when resumed with matching settings. Use the historical
source snapshot to continue a format-3 checkpoint. Existing weights still load
for evaluation.

`settings.yaml` and checkpoints record the resolved transform, scheduler,
seed, Git revision when available and SHA-256 hashes of the snapshotted files.
`history.csv` records the LR used in each epoch (`learning_rate`) and the LR
after validation (`next_learning_rate`).

## Original-resolution pixel evaluation

```bash
python -u -m scripts.evaluate_coarse --checkpoint PATH/TO/best_dice.pt
```

Use `--limit 1 --thresholds 0.5` for a short functional check.
Partial evaluations must not be reported as full validation results.

## Lesion-level evaluation

Supply the team's trusted metrics implementation explicitly:

```bash
python -u -m scripts.evaluate_coarse_lesions --checkpoint PATH/TO/best_dice.pt --metrics-file PATH/TO/metrics.py --thresholds 0.1 0.3 0.5 0.7 0.9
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
python -u -m scripts.visualize_coarse --checkpoint PATH/TO/best_dice.pt --limit 3 --threshold 0.5
```

## Plot training history

```bash
python -u -m scripts.plot_coarse_history --run PATH/TO/TRAINING_RUN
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
