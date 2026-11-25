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
| `--seed N` | Override `experiment.seed` in `configs/experiment.yaml` for model initialization, shuffling and augmentation. The effective seed is saved and must match on resume. |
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

Run these Bash blocks from the AIStation checkout. The SSH pull uses the key
already configured on AIStation. Compare the printed commit with the reviewed
GitHub commit. The preflight checks the augmentation imports and CUDA
availability before the smoke test.

```bash
set -e
source ../microaneurysm-segmentation-source/.venv/bin/activate
git switch feature/coarse-unet
git pull --ff-only git@github.com:kaylinnvk/microaneurysm-segmentation.git feature/coarse-unet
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
source ../microaneurysm-segmentation-source/.venv/bin/activate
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

## Two-epoch augmentation repeatability check

Run this in Bash from the AIStation checkout. The pull uses the existing SSH
key. Enter the full diagnostic commit hash when prompted. Both jobs use the
same GPU in the same session and keep the current CUDA and determinism settings.

```bash
set -e
source ../microaneurysm-segmentation-source/.venv/bin/activate
git switch feature/coarse-unet
git pull --ff-only git@github.com:kaylinnvk/microaneurysm-segmentation.git feature/coarse-unet
read -r -p 'Full diagnostic commit hash: ' repeat_commit
[[ "$repeat_commit" =~ ^[0-9a-f]{40}$ ]]
git switch --detach "$repeat_commit"
test "$(git rev-parse HEAD)" = "$repeat_commit"
git diff --quiet HEAD --
python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.__version__, torch.cuda.get_device_name())'

for run in a b; do
  python -u -m src.training.train_coarse_unet \
    --epochs 2 --batch-size 2 --workers 2 --positive-weight 100 \
    --augmentation geometric --scheduler none --diagnostic-batches 5 \
    --output-dir "outputs/coarse_repeat_geometric_$run"
done

diff -u outputs/coarse_repeat_geometric_a/diagnostics.jsonl \
        outputs/coarse_repeat_geometric_b/diagnostics.jsonl
```

Each job starts from fresh weights with seed 42, CUDA AMP, and full training
and validation splits for both epochs. The first JSON Lines record contains
the initial model-state SHA-256 and runtime settings. The next records give
the ordered image IDs and SHA-256 fingerprints of each collated RGB, lesion
mask and validity mask tensor for the first five training batches per epoch.
They also contain the batch loss, LR and skip flag. Each epoch record contains
train and validation loss, resized validation Dice, LR used and next LR,
and skipped and successful update counts. The logs omit timing metrics and
output paths so they can be compared directly.

If the logs differ, check runtime and initial weights first, then batch IDs,
augmented tensors and batch losses in order. Matching input fingerprints with
different losses moves the investigation to numerical computation and updates.
Matching logs cover the sampled inputs and aggregate metrics. They do not
establish bitwise equality of every GPU operation. The logger reads the batches
already consumed by training and can add elapsed time.

### Strict deterministic replay

The first AIStation repeatability pair matched the initial weights, runtime
settings, sampled batches and first batch loss. Batch 2 loss differed by
about 2.15e-6. That is the first recorded numerical difference. Equal batch 1
losses do not establish that the logits, gradients or first update matched.

Use `--deterministic` to request strict PyTorch algorithms, enable cuDNN
determinism and disable cuDNN benchmarking. Known unsupported operations
raise an error naming the operation. On CUDA, export
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. PyTorch 2.5.1 also
accepts `:16:8`. Effective settings are saved in `settings.yaml` and the
checkpoint, and are included in `diagnostics.jsonl` when batch logging is
enabled. Without the flag, the trainer leaves backend settings as configured
by the environment.

Run the following from the AIStation checkout in a single GPU allocation
once the strict-mode commit is available.

```bash
set -e
source ../microaneurysm-segmentation-source/.venv/bin/activate
git switch feature/coarse-unet
git -c core.sshCommand='ssh -i /124040053/.aistation-ssh/github_aistation -o IdentitiesOnly=yes' \
  pull --ff-only git@github.com:kaylinnvk/microaneurysm-segmentation.git feature/coarse-unet
read -r -p 'Full strict-mode commit hash: ' repeat_commit
[[ "$repeat_commit" =~ ^[0-9a-f]{40}$ ]]
git switch --detach "$repeat_commit"
test "$(git rev-parse HEAD)" = "$repeat_commit"
git diff --quiet HEAD --
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name())'

for run in a b; do
  python -u -m src.training.train_coarse_unet \
    --epochs 2 --batch-size 2 --workers 2 --positive-weight 100 \
    --augmentation geometric --scheduler none --diagnostic-batches 5 --deterministic \
    --output-dir "outputs/coarse_repeat_geometric_strict_${run}"
done

diff -u outputs/coarse_repeat_geometric_strict_a/diagnostics.jsonl \
        outputs/coarse_repeat_geometric_strict_b/diagnostics.jsonl
```

Both replays use fresh weights, CUDA AMP and the same augmentation policy.
Compare the two strict runs with each other. Deterministic CUDA implementations
can take more time and memory and can produce different floating-point results
from the default implementations. Keep the GPU, software versions, worker
count and data fixed. If an unsupported operation stops the first run, save
the traceback before changing AMP or any model operation.

#### AIStation result

Both strict two-epoch runs completed on commit `2dae028c8364c2bec74f060d09fbd9e00a229949`
with PyTorch 2.5.1, CUDA 12.1, seed 42, CUDA AMP and geometric augmentation.
The reported `diff` found identical `diagnostics.jsonl` files. This confirms
repeatability of the recorded quantities in this short check on that
environment, including initial weights, the five sampled batches per epoch,
their losses and skip flags, and the epoch summaries. It does not establish
repeatability for every batch, longer runs or other environments, or explain
the full Dice gap between the earlier 50-epoch runs.

| Mode | Approx. seconds per training epoch | Peak allocated GPU memory |
|---|---:|---:|
| Default | 25 s | 3.22 GiB |
| Strict deterministic | 82 s | 3.78 GiB |

Strict mode took about 3.3× as long and used 0.56 GiB more peak allocated
memory in this comparison. Epoch times cover the training pass and exclude
validation and checkpoint saving.

#### Earlier exploratory original-resolution validation

Each run's `best_dice.pt` was evaluated on all 149 DDR validation images.
Both evaluations used threshold 0.5. The pixel evaluator uses `probability > 0.5`
and the lesion evaluator uses `probability >= 0.5`. The five lesion summaries
and all five archived `metrics_used.py` files match SHA-256
`3329c439809207785d68f1db7644696409f9cd83c402622075fbd66cba533174`.

| Run | Selected epoch | Pooled pixel Dice | Lesion sensitivity | Lesion false positives/image |
|---|---:|---:|---:|---:|
| `coarse_baseline_fresh` | 38 | 0.4130 | 0.4339 | 4.83 |
| `coarse_augmentation` | 40 | 0.4313 | 0.5571 | 6.24 |
| `coarse_scheduler` | 31 | 0.3924 | 0.4319 | 5.79 |
| `coarse_combined` | 15 | 0.2426 | 0.5994 | 43.72 |
| `coarse_geometric_plateau_loss` | 49 | 0.4135 | 0.5239 | 5.53 |

Augmentation-only gave the highest pixel Dice and detected more lesions than
the fresh baseline, with about 1.41 more false positives per image. The
Dice-scheduled combined run gave the highest lesion sensitivity and the
largest false-positive burden. The loss-scheduled run landed between
augmentation-only and the fresh baseline on sensitivity and false positives.
The scheduler-only run had nearly the same lesion sensitivity as the fresh
baseline, with more false positives and lower pixel Dice. These single-run
validation results describe the observed trade-offs. They do not estimate
seed-to-seed variability or establish a causal effect of scheduling.

#### Paired multi-seed comparison

For the next training comparison, use three paired seeds (42, 123 and 2026).
For each seed, start a fresh 50-epoch baseline and a fresh 50-epoch geometric
augmentation run, both with scheduler `none`. Pass the seed with `--seed`.
Omitting it uses `experiment.seed` from `configs/experiment.yaml`. Each
run has its own output directory and retains the resolved settings and source
snapshot.

Use the same pinned trainer commit, DDR splits and data, GPU and software
environment, strict determinism with `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
CUDA AMP, two workers, batch size 2, and the existing model, loss and
optimizer settings for all six runs. Select checkpoints by resized validation
Dice and evaluate them at original resolution with the same pixel and lesion
evaluators. Report per-seed results and mean and sample standard deviation
across seeds, including the paired augmentation-minus-baseline differences.
Keep DDR test and IDRiD reserved for later evaluation.

Run from the AIStation checkout in one GPU allocation after the seed-override
commit is available. The commands check the working tree before switching
from a detached checkout and use the existing `origin` with the AIStation
SSH key. The smoke test runs up to eight batches per split and verifies the
saved seed, AMP and determinism settings before the six full runs.

```bash
set -e
source ../microaneurysm-segmentation-source/.venv/bin/activate
git status --short --branch
test -z "$(git status --porcelain)"
git switch feature/coarse-unet
GIT_SSH_COMMAND='ssh -i /124040053/.aistation-ssh/github_aistation -o IdentitiesOnly=yes' \
  git -c url."git@github.com:".insteadOf=https://github.com/ \
  pull --ff-only origin feature/coarse-unet
read -r -p 'Full seed-override commit hash: ' seed_commit
[[ "$seed_commit" =~ ^[0-9a-f]{40}$ ]]
git merge-base --is-ancestor "$seed_commit" HEAD
git switch --detach "$seed_commit"
test "$(git rev-parse HEAD)" = "$seed_commit"
test -z "$(git status --porcelain)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name())'

smoke_dir=outputs/coarse_strict_geometric_seed123_smoke
test ! -e "$smoke_dir"
python -u -m src.training.train_coarse_unet \
  --seed 123 --epochs 1 --max-batches 8 --batch-size 2 --workers 2 --positive-weight 100 \
  --augmentation geometric --scheduler none --deterministic --output-dir "$smoke_dir"
python -c 'import sys, yaml; from pathlib import Path; s = yaml.safe_load(Path(sys.argv[1]).read_text()); assert s["seed"] == 123 and s["amp"] and s["determinism"]["deterministic_algorithms"] and not s["determinism"]["deterministic_warn_only"], s' "$smoke_dir/settings.yaml"

for seed in 42 123 2026; do
  for augmentation in none geometric; do
    test ! -e "outputs/coarse_strict_${augmentation}_seed${seed}"
  done
done

for seed in 42 123 2026; do
  for augmentation in none geometric; do
    python -u -m src.training.train_coarse_unet \
      --seed "$seed" --epochs 50 --batch-size 2 --workers 2 --positive-weight 100 \
      --augmentation "$augmentation" --scheduler none --deterministic \
      --output-dir "outputs/coarse_strict_${augmentation}_seed${seed}"
  done
done
```

#### Strict multi-seed results

All six backups use commit `8a77e6fe8e69818d452d46ada01d6111854f65a6`
and matching source and split hashes. They record CUDA AMP, PyTorch
`2.5.1+cu121`, strict deterministic algorithms, cuDNN determinism enabled,
cuDNN benchmarking disabled and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Each
history contains 50 epochs at LR `1e-4` with no scheduler. The archived
`last.pt` files are from epoch 50. Each `best_dice.pt` matches the first
epoch attaining the highest resized validation Dice and the checkpoint epoch
recorded by both evaluators.

Both evaluators covered the same 149 DDR validation image IDs in manifest
order at threshold 0.5. Pixel Dice is pooled at original resolution using
`probability > 0.5`. Lesion evaluation uses `probability >= 0.5` and the
same reviewed metrics file as the exploratory runs. All six archived
metrics files and recorded hashes match SHA-256
`3329c439809207785d68f1db7644696409f9cd83c402622075fbd66cba533174`.

| Seed | Augmentation | Selected epoch | Pooled pixel Dice | Lesion sensitivity | Lesion false positives/image |
|---:|---|---:|---:|---:|---:|
| 42 | None | 29 | 0.4105 | 0.3885 | 3.43 |
| 42 | Geometric | 49 | 0.4220 | 0.5004 | 4.65 |
| 123 | None | 31 | 0.4227 | 0.4800 | 5.52 |
| 123 | Geometric | 50 | 0.4247 | 0.4890 | 3.85 |
| 2026 | None | 47 | 0.4000 | 0.5074 | 8.74 |
| 2026 | Geometric | 45 | 0.4193 | 0.4937 | 3.82 |

Paired differences are geometric augmentation minus no augmentation at the
same seed. A negative false-positive difference indicates fewer false positives.

| Seed | Δ pixel Dice | Δ lesion sensitivity | Δ lesion false positives/image |
|---:|---:|---:|---:|
| 42 | +0.0115 | +0.1119 | +1.22 |
| 123 | +0.0020 | +0.0090 | −1.66 |
| 2026 | +0.0193 | −0.0137 | −4.93 |

| Across three seeds | Pixel Dice mean ± sample SD | Lesion sensitivity mean ± sample SD | Lesion false positives/image mean ± sample SD |
|---|---:|---:|---:|
| None | 0.4111 ± 0.0113 | 0.4587 ± 0.0623 | 5.90 ± 2.68 |
| Geometric | 0.4220 ± 0.0027 | 0.4944 ± 0.0057 | 4.11 ± 0.47 |
| Paired difference | +0.0109 ± 0.0087 | +0.0357 ± 0.0669 | −1.79 ± 3.08 |

Geometric augmentation improved pixel Dice in all three pairs. At seed 42
the higher lesion sensitivity came with more false positives. Seed 123
improved on both lesion metrics, while seed 2026 had slightly lower
sensitivity and substantially fewer false positives. These are descriptive
validation results from three seeds on one split. DDR test and IDRiD remain
reserved for later evaluation.

For integration, use a predeclared checkpoint rule, such as seed 42 with
selection by resized validation Dice, and hold the resulting coarse
checkpoint fixed across selector comparisons. Smoke-test the trained coarse
and patch models together, verify original-resolution alignment and patch
merging, and compare selectors with fixed patch budgets, the same lesion
protocol and a coarse-only reference. See [experiment conventions](experiments.md)
and the [pipeline interfaces](interfaces.md).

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
