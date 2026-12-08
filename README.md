# Learning Where to Refine: Benefit-Aware Patch Selection for Microaneurysm Segmentation

DDA4220 Deep Learning · The Chinese University of Hong Kong, Shenzhen

## Overview

Microaneurysms are small retinal lesions associated with diabetic retinopathy. Their small size makes accurate segmentation challenging, especially when retinal images are downsampled.

This project investigates whether **learning which patches benefit most from high-resolution refinement** can improve segmentation efficiency under limited computational budgets.

Our proposed pipeline:

1. **Coarse U-Net:** Generate initial segmentation predictions.
2. **Patch Generation:** Identify candidate regions for refinement.
3. **Patch Selection:** Compare random, probability-based, uncertainty-based, and learned benefit-aware selection.
4. **Patch U-Net:** Refine selected regions at high resolution.
5. **Evaluation:** Compare lesion sensitivity, false positives per image, Dice score, and runtime across fixed patch budgets.

## Datasets

- **DDR:** Model development and training.
- **IDRiD:** External evaluation.

Datasets are not included in this repository.

## Final reproducible pipeline

The final report uses the frozen coarse U-Net, Patch U-Net, V0 selector, and
V4b (seed 43) selector specified in
[the frozen protocol](docs/frozen_test_protocol.md). Final evaluation uses
native 256 x 256 patches with stride 128, uniform overlap aggregation,
alpha=0.5 fusion, threshold=0.5, and K=5/10/25. The validation-selected
hybrid is V4b/uncertainty percentile-rank fusion with V4b weight 0.75.

Use [the final DDR results](docs/final_evaluation_results.md) and
[external IDRiD results](docs/external_idrid_evaluation.md) as the source of
truth; IDRiD is external evaluation and is not pooled with DDR. The final
figure/table inventory and all ignored-artifact locations are recorded in
[the archival manifest](docs/report/artifact_backup_manifest.md).

Checkpoints, saved outputs, prediction caches, raw data, and AIStation
environment exports are deliberately excluded from Git. They must be restored
from the team OneDrive archive according to the archival manifest before
reproducing frozen results.

## Repository Structure

```text
microaneurysm-segmentation/
├── configs/                 # Dataset and experiment settings
├── data/
│   ├── raw/                 # Original datasets (not tracked)
│   ├── processed/           # Preprocessed data (not tracked)
│   └── splits/              # Train/validation/test splits
├── src/
│   ├── data_processing/     # Dataset loading, preprocessing, patches
│   ├── models/              # Coarse U-Net, patch U-Net, MLP selector
│   ├── selection/           # Patch selection strategies
│   ├── training/            # Model training code
│   ├── evaluation/          # Metrics and benchmarking
│   └── pipeline.py          # End-to-end integration
├── scripts/                 # Executable scripts
├── notebooks/               # Exploration and cloud notebooks
├── tests/                   # Automated tests
├── docs/                    # Technical documentation
├── results/                 # Shareable experiment summaries
└── outputs/                 # Checkpoints and predictions (not tracked)
```

## Getting Started

Use Python 3.12 and create a virtual environment.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install project dependencies:

```bash
python -m pip install -e ".[dev]"
```

Install PyTorch separately according to your computing platform.

See [the data guide](docs/data.md) for dataset loading, training augmentation,
FOV filtering, and local coordinate/patch caching. Interface conventions are
documented in [docs/interfaces.md](docs/interfaces.md).
For baseline two-stage inference, evaluation, experiment sweeps, checkpoint
contracts, and output interpretation, see the
[pipeline integration guide](docs/pipeline_usage.md).

Historical development commands in `docs/pipeline_usage.md` using budgets
50/100/200, and `scripts/generate_fixed_selector_targets.py`, are retained for
research provenance only. They are superseded by the frozen final protocol and
must not be used to reproduce or extend final reported results.

## Collaboration

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch workflows, file organization, and instructions for sharing trained models.

Model checkpoints are shared through OneDrive rather than committed to GitHub.
