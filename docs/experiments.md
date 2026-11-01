# Experiment plan and conventions

## Goal

Evaluate whether learned **benefit-aware** patch selection improves microaneurysm segmentation relative to simpler selection methods under the same high-resolution refinement budget.

## Fixed comparison

| Element | Initial plan |
|---|---|
| Training/development | DDR official train / valid |
| Internal final test | DDR official test |
| External evaluation | IDRiD, with official train/test subsets identified separately |
| Candidate grid | Original-resolution 256×256 patches, stride 128 |
| Patch budgets | 50, 100, 200 |
| Selectors | Random, coarse probability, coarse uncertainty, learned MLP benefit |
| Segmentation models | Same trained coarse U-Net and patch U-Net across selectors |
| Merge baseline | Average overlapping patch probabilities; retain coarse outside coverage |

## Evaluation principles

- Candidate lists, preprocessing, checkpoints, and patch budgets should be identical across selection strategies.
- No ground truth is available to the selector at inference; using masks to choose patch-U-Net **training** examples is allowed.
- Select at most `min(K, number_of_candidates)` distinct patches for each image.
- Tune thresholds and hyperparameters using DDR validation, not DDR test or IDRiD.
- Report random baseline with fixed image-specific seeds and preferably repeated runs.
- Record end-to-end runtime, including candidate scoring, patch inference, and merging; measure on the same hardware.

## Metrics to implement and define before experiments

- **Lesion-level sensitivity:** Requires a documented matching rule between annotated and predicted lesion components.
- **False positives per image:** Requires the same lesion-matching rule and explicit handling of empty GT masks.
- **Dice:** Use original-resolution prediction vs original-resolution binary GT; document empty-mask convention.
- **Runtime / cost:** Include candidate generation and selection overhead, number of refined patches, and inference time.

Do not describe nearest-neighbor annotation survival as model sensitivity. The DDR-train-only annotation-preservation analysis suggested 1024×1024 as the initial coarse resolution; it is a preprocessing diagnostic, not evidence of learned model accuracy.

## Suggested experiment log

Record one row per dataset, selector, patch budget, and evaluation run:

```csv
run_id,dataset,split,selector,budget,seed,coarse_checkpoint,patch_checkpoint,selector_checkpoint,lesion_sensitivity,fp_per_image,dice,runtime_seconds
```

Checkpoints and large outputs stay outside Git; small aggregate CSVs may be committed to `results/`. Document hardware and final preprocessing configuration in the report. The learned selector's benefit targets need special care to avoid training/evaluation leakage; ideally use out-of-fold or otherwise explicitly documented training predictions.

## Before final reporting

- Verify GitHub Actions tests pass without raw datasets.
- Smoke-test the complete pipeline with trained models, not only dummy models.
- Define lesion-matching and postprocessing once, then use them across all baselines.
- Verify predictions align with original-resolution masks.
- Report both DDR internal testing and IDRiD external generalization clearly.
