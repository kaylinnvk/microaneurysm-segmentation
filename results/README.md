# Experiment Results

This directory contains small, version-controlled experiment summaries.

Large model checkpoints, prediction masks, and training artifacts are stored in `outputs/`, which is excluded from Git.

Each completed experiment should record:

- Experiment ID and selection strategy
- Patch budget
- Dataset and evaluation split
- Random seed
- Model/checkpoint identifiers
- Lesion-level sensitivity
- False positives per image
- Dice coefficient
- Inference runtime
- Configuration and Git commit used

Results will be added after the evaluation pipeline is implemented.

Only evaluated experiment results should be committed. Exploratory or incomplete runs should remain in `outputs/`.