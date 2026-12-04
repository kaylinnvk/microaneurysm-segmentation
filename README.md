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

## Collaboration

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch workflows, file organization, and instructions for sharing trained models.

Model checkpoints are shared through OneDrive rather than committed to GitHub.
