# Learning Where to Refine: Benefit-Aware Patch Selection for Microaneurysm Segmentation

**DDA4220 Deep Learning · The Chinese University of Hong Kong, Shenzhen**<br>
**Team:** Clementine (Coarse U-Net), Melinda (Patch U-Net), Catherine (learned selector), and Kaylinn (data, integration, and final evaluation)

Microaneurysms are one of the earliest signs of diabetic retinopathy, but their small size and low contrast make them difficult to segment. Processing images at full resolution can help preserve these small lesions but comes at a high computational cost. Therefore, we investigate a selective refinement framework combining a Coarse U-Net for initial segmentation, a multilayer perceptron (MLP) for predicting refinement benefit, and a Patch U-Net for full-resolution refinement. 

![Selective-refinement pipeline](docs/assets/pipeline_architecture.png)

## Method

The pipeline first produces a full-image probability map with a Coarse U-Net. It ranks native-resolution candidate patches, refines the top *K* with a Patch U-Net, and uniformly averages overlapping patch probabilities before fusing them with the coarse map. The frozen protocol uses 256 × 256 patches, stride 128, fusion weight 0.5, and threshold 0.5. Candidate coordinates are native-image `(x, y)` top-left locations.

*K* is a matched **patch budget**, not a matched computational cost: selector feature extraction can outweigh the Patch U-Net work it saves. Full interface and protocol details are in [interfaces](docs/interfaces.md) and the [frozen test protocol](docs/frozen_test_protocol.md).

| Strategy | Ranking signal |
| --- | --- |
| Random | Deterministic per-image random order; reference baseline |
| Probability | Maximum coarse probability in a patch |
| Uncertainty | Mean coarse binary entropy in a patch |
| V0 | Lightweight MLP predicting local refinement benefit from coarse features |
| V4b | Expanded benefit-prediction MLP with coarse and component features |
| Hybrid | Fixed within-image blend of V4b and uncertainty ranks |

## Key findings

- On the held-out DDR test set, uncertainty selection at K=25 reached Dice 0.28579 versus 0.29099 for exhaustive equal fusion: 98.21% of exhaustive Dice at a measured 4.843× end-to-end speedup (100.40 vs 486.24 ms/image).
- Learned selection did not consistently outperform probability or uncertainty. The primary reported learned comparison—hybrid K=5 versus uncertainty K=5—had a Dice difference of −0.00660 (nominal 95% CI [−0.01182, −0.00179]).
- Oracle diagnostics on DDR validation showed headroom, but require ground truth and are not deployable. V4b improved a local development ranking target without yielding a consistent final segmentation gain.
- Refinement did not transfer reliably to the external 27-image IDRiD test set: coarse-only Dice was 0.3598, and no tested refinement setting exceeded it. DDR and IDRiD results are reported separately.
- V4b and hybrid were slower than exhaustive fusion in the measured DDR benchmark despite using fewer patches. Their overhead is consistent with all-candidate component-feature extraction, but component-level profiling did not establish its exact cause.

### Held-out DDR results

All rows use threshold 0.5; selective rows use fusion weight 0.5. Dice is pooled pixel Dice, lesion sensitivity uses one-to-one 8-connected lesion matching, and random is the mean of five frozen seeds. The table shows the primary learned budget (K=5) and the larger K=25 efficiency comparison; complete K=10 results and uncertainty estimates are in the [frozen DDR evaluation](docs/final_evaluation_results.md).

| Method | Budget | Dice | Lesion sensitivity | FP/image |
| --- | ---: | ---: | ---: | ---: |
| Coarse-only | 0 | 0.26738 | 47.48% | 10.498 |
| Exhaustive equal fusion | all | **0.29099** | **50.56%** | 11.373 |
| Random | 5 / 25 | 0.26839 / 0.27295 | 47.83% / **48.97%** | 10.762 / 11.573 |
| Probability | 5 / 25 | **0.27533** / 0.28539 | 46.94% / 47.82% | 10.400 / 10.227 |
| Uncertainty | 5 / 25 | 0.27167 / **0.28579** | 45.76% / 47.62% | 9.764 / 10.182 |
| V0 | 5 / 25 | 0.26830 / 0.27563 | 47.62% / 48.36% | 10.244 / 10.116 |
| V4b | 5 / 25 | 0.27134 / 0.27385 | 46.79% / 47.33% | 9.796 / 9.804 |
| Hybrid | 5 / 25 | 0.26506 / 0.27592 | 45.66% / 47.43% | **9.667** / **9.756** |

![DDR held-out Dice versus patch budget](docs/assets/ddr_dice_vs_budget.png)

The [external IDRiD evaluation](docs/external_idrid_evaluation.md) documents the cross-dataset degradation. Runtime was measured only on DDR; it includes inference, candidate generation, scoring, patch reconstruction, and fusion, but excludes disk I/O, checkpoint loading, metrics, logging, and output writes.

## Qualitative examples

These purposively selected examples illustrate TP preservation, a high-FP failure, external degradation, and actual K=5 selections; they are not aggregate-performance estimates. Display-only dilation does not change predictions or metrics.

![Qualitative segmentation comparison](docs/assets/qualitative_segmentation_comparison.png)

![K=5 patch selections](docs/assets/qualitative_patch_selection.png)

Additional figures, oracle diagnostics, and the exploratory FOV analysis are linked from the [frozen DDR evaluation](docs/final_evaluation_results.md) and [MLP experiment log](docs/mlp_selector_experiments.md). Exploratory FOV patch-count reductions are not measured latency savings.

## Quick start

### Fresh clone: install and test

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

Install the platform-appropriate PyTorch build separately if needed. A fresh clone includes source code, split manifests, documentation, and small README figures, but not licensed images, checkpoints, prediction caches, or experimental outputs.

### Reproduce a representative frozen cached evaluation

After restoring the DDR cache and the required checkpoint from the artifact manifest, run:

```bash
python scripts/compare_cached_selectors.py \
  --cache-dir predictions/ddr_test_final_frozen \
  --output-dir outputs/ddr_test_frozen_reproduction \
  --patch-size 256 --budgets 5 10 25 --fusion-alphas 0.5 \
  --threshold 0.5 --overlap-weight uniform \
  --selectors random probability uncertainty learned hybrid \
  --selector-checkpoint outputs/selector/expanded_variants/v4b/seed_43/best.pt \
  --hybrid-mlp-weight 0.75 --random-seeds 42 123 456 789 2026
```

This command evaluates V4b (`learned`) and hybrid with the V4b checkpoint. V0 uses its separate checkpoint; exact commands for all three learned configurations are in the [reproduction guide](docs/reproduction.md). Creating caches or running GPU inference additionally requires raw data plus coarse and Patch U-Net checkpoints; see the [data guide](docs/data.md) and [artifact manifest](docs/report/artifact_backup_manifest.md). Do not retrain or tune on the frozen test set when reproducing the reported results.

## Documentation and artifacts

| Topic | Source |
| --- | --- |
| Data preparation and preprocessing | [Data guide](docs/data.md) |
| Frozen settings and checkpoints | [Frozen test protocol](docs/frozen_test_protocol.md) |
| DDR quality, runtime, and statistical results | [Frozen DDR evaluation](docs/final_evaluation_results.md) |
| External IDRiD evaluation | [IDRiD evaluation](docs/external_idrid_evaluation.md) |
| Learned-selector development and ablations | [MLP experiment log](docs/mlp_selector_experiments.md) |
| Exploratory FOV analysis | [FOV analysis](docs/experiments/fov_selection_analysis.md) |
| Reproduction guide | [Frozen-result reproduction guide](docs/reproduction.md) |
| Artifact locations and recovery status | [Artifact backup manifest](docs/report/artifact_backup_manifest.md) |

Large checkpoints, raw data, prediction caches, and generated outputs are intentionally excluded from Git and are maintained separately in the team’s OneDrive research archive. The [artifact backup manifest](docs/report/artifact_backup_manifest.md) records expected paths, availability, and known missing or unverified items; it does not claim that every artifact has been uploaded.

## Team contributions

| Area | Owner |
| --- | --- |
| Coarse U-Net | Clementine |
| Patch U-Net | Melinda |
| Learned selector and qualitative/FOV analysis | Catherine |
| Data preparation, integration, and frozen evaluation | Kaylinn |
