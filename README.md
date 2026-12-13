# Learning Where to Refine: Benefit-Aware Patch Selection for Microaneurysm Segmentation

**DDA4220 Deep Learning · The Chinese University of Hong Kong, Shenzhen**
**Team:** Clementine (Coarse U-Net), Melinda (Patch U-Net), Catherine (learned selector), and Kaylinn (data, integration, and final evaluation).

Microaneurysms (MAs) are tiny retinal lesions associated with diabetic retinopathy. Full-resolution refinement can recover MAs, but running a Patch U-Net everywhere is expensive and can introduce false positives. This project asks:

> Can a selector learn which patches are worth refining, so a two-stage system retains exhaustive-refinement quality with far fewer Patch U-Net evaluations?

Our system first produces a coarse full-image probability map, ranks native-resolution candidate patches, runs a Patch U-Net on only the top-K candidates, and fuses those predictions into the coarse map.

![Selective-refinement pipeline](docs/assets/pipeline_architecture.png)

Candidate coordinates are native-image `(x, y)` top-left locations. The final protocol uses 256 × 256 patches with a stride of 128 pixels, uniform overlap aggregation, fusion weight 0.5, and threshold 0.5. See [interfaces](docs/interfaces.md) and [the frozen protocol](docs/frozen_test_protocol.md).

## Project overview and key findings

- **Oracle diagnostics showed potential, not a deployable solution.** On DDR validation, a ground-truth-dependent standalone-benefit oracle reached Dice 0.47716 at K=25, versus 0.46461 for exhaustive equal fusion.
- **Learned ranking improved a local development target, but not final segmentation consistently.** The morphology-aware V4b MLP was the strongest expanded-feature model for OOF standalone benefit at small budgets, while simple probability/uncertainty heuristics achieved higher selective Dice on frozen DDR test at K=25.
- **Selective refinement can be efficient on DDR.** Frozen uncertainty selection at K=25 reached Dice 0.28579 versus 0.29099 for exhaustive fusion (98.21% of exhaustive Dice), with measured 100.40 ms/image versus 486.24 ms/image for exhaustive fusion.
- **Refinement did not transfer reliably to IDRiD.** On the external 27-image IDRiD test set, coarse-only Dice was 0.3598 and every tested refinement configuration was lower. DDR and IDRiD are reported separately and are never pooled.
- **Feature cost matters.** V4b and hybrid used fewer Patch U-Net evaluations but were slower than exhaustive fusion in the measured DDR benchmark because current morphology extraction is expensive.
- **Background selection is an observed limitation, not a complete explanation.** The post-hoc FOV audit found genuine out-of-FOV selections for learned methods. A separate DDR-validation filtering ablation did not consistently improve Dice; its patch-count reductions are not measured latency savings.

The frozen protocol and saved result documents linked below are the numerical source of truth.

## Methodology

### Data and preprocessing

DDR supplies 383/149/225 train/validation/test images. IDRiD's official 27-image test set is an external evaluation set; it was not used for fine-tuning or threshold optimization in the frozen workflow. RGB images are aspect-preservingly resized and padded to 1024 × 1024 for the Coarse U-Net, then probabilities are restored to native resolution. MA masks are binarized where mask values are positive.

See [data layout and preprocessing](docs/data.md), [coordinate conventions](docs/interfaces.md), and [the frozen protocol](docs/frozen_test_protocol.md).

### Segmentation networks

| Component | Input and configuration | Role in the final pipeline |
| --- | --- | --- |
| **Coarse U-Net** | RGB image resized/padded to 1024 × 1024; base width 16 | Produces a full-image probability map, restored to native resolution. |
| **Patch U-Net** | Native RGB 256 × 256 crop; widths 16, 32, 64, and 128 with GroupNorm | Refines only selected candidates; running it on every candidate is the exhaustive reference. |

### Patch-selection strategies

All selectors rank the same native 256 × 256 candidate grid with a stride of 128 pixels from coarse outputs. Selective evaluation uses K = 5, 10, or 25; random results average frozen seeds 42, 123, 456, 789, and 2026.

| Category | Selector | Frozen configuration |
| --- | --- | --- |
| Random baseline | **Random** | Deterministic per-image candidate shuffle. |
| Heuristic | **Probability** | Maximum coarse probability in a candidate. |
| Heuristic | **Uncertainty** | Mean binary entropy in a candidate. |
| Learned | **V0** | Seven coarse probability/entropy features; 7 → 32 → 16 → 1 ReLU MLP, 801 parameters. |
| Learned | **V4b** | V0 features, 95th/99th percentiles and entropy-fraction features, plus 12 local component features; 22 → 32 → 16 → 1 ReLU MLP, 1,281 parameters. |
| Hybrid | **Hybrid** | Fixed 0.75 V4b and 0.25 uncertainty within-image percentile-rank mix. |

### Learned benefit prediction

The learned target is standalone local lesion-level benefit, rather than global Dice gain:

```math
B_j = (TP_{\mathrm{refined},j} - TP_{\mathrm{coarse},j})
- \lambda_{\mathrm{FP}}(FP_{\mathrm{refined},j} - FP_{\mathrm{coarse},j}),
\qquad \lambda_{\mathrm{FP}} = 1.
```

TP/FP counts use local one-to-one 8-connected component matching. Targets use out-of-fold segmentation predictions; deployment selectors use only coarse-probability-derived features. With stable within-image percentile ranks, the hybrid score is

```math
s_j = 0.75 R(\widehat{B}^{\mathrm{V4b}}_j) + 0.25 R(\overline{H}_j)
```

### Prediction fusion

For selected-patch union $U_K$, overlapping patch probabilities are uniformly averaged into $p_{\mathrm{patch}}(x)$, then fused as

```math
p_{\mathrm{final}}(x) =
\begin{cases}
(1-\alpha)p_{\mathrm{coarse}}(x) + \alpha p_{\mathrm{patch}}(x), & x \in U_K, \\
p_{\mathrm{coarse}}(x), & x \notin U_K,
\end{cases}
\qquad \alpha=0.5.
```

Final foreground is $p_{\mathrm{final}}(x) \ge 0.5$. The [paper-writing notes](docs/report/learned_selector_paper_notes.md) and [MLP experiment log](docs/mlp_selector_experiments.md) contain OOF, normalisation, architecture, and ablation details.

## Key experimental results

### Dataset scope

| Dataset / split | Images | Role | Status |
| --- | ---: | --- | --- |
| DDR train / validation / test | 383 / 149 / 225 | Development / final frozen internal test | DDR test is final held-out quality evidence. |
| IDRiD official test | 27 | External frozen quality evaluation | Separate report; no runtime benchmark. |
| DDR validation | 149 | Development and exploratory FOV filtering | Not final test evidence. |

### Final-result provenance

Reported final segmentation values are transcribed from the frozen output summaries below; the Markdown reports are readable consolidations, not substitute experimental runs. Random rows are arithmetic means of the five frozen seed-specific pooled results (seeds 42, 123, 456, 789, and 2026); the remaining selector rows use one frozen configuration/checkpoint.

| Result group | Frozen source artifact | Readable summary |
| --- | --- | --- |
| DDR coarse, patch-only, and exhaustive fusion | [`outputs/ddr_test_frozen_baselines_corrected/summary.json`](outputs/ddr_test_frozen_baselines_corrected/summary.json) | [`docs/final_evaluation_results.md`](docs/final_evaluation_results.md) |
| DDR random, probability, uncertainty, and V0 | [`outputs/ddr_test_frozen_v0/summary.json`](outputs/ddr_test_frozen_v0/summary.json) | [`docs/final_evaluation_results.md`](docs/final_evaluation_results.md) |
| DDR V4b and hybrid | [`outputs/ddr_test_frozen_v4b_hybrid/summary.json`](outputs/ddr_test_frozen_v4b_hybrid/summary.json) | [`docs/final_evaluation_results.md`](docs/final_evaluation_results.md) |
| IDRiD coarse, patch-only, and exhaustive fusion | [`outputs/idrid_test_frozen_baselines/summary.json`](outputs/idrid_test_frozen_baselines/summary.json) | [`docs/external_idrid_evaluation.md`](docs/external_idrid_evaluation.md) |
| IDRiD random, probability, uncertainty, and V0 | [`outputs/idrid_test_frozen_v0/summary.json`](outputs/idrid_test_frozen_v0/summary.json) | [`docs/external_idrid_evaluation.md`](docs/external_idrid_evaluation.md) |
| IDRiD V4b and hybrid | [`outputs/idrid_test_frozen_v4b_hybrid/summary.json`](outputs/idrid_test_frozen_v4b_hybrid/summary.json) | [`docs/external_idrid_evaluation.md`](docs/external_idrid_evaluation.md) |
| DDR runtime | [`outputs/ddr_test_frozen_runtime_v2/runtime_summary.csv`](outputs/ddr_test_frozen_runtime_v2/runtime_summary.csv) and [`per_image_runtime.csv`](outputs/ddr_test_frozen_runtime_v2/per_image_runtime.csv) | [`docs/final_evaluation_results.md`](docs/final_evaluation_results.md) |

Use the corrected DDR baseline summary above, not the earlier baseline output. Older results under `results/` use superseded protocols and budgets and must not be cited as final frozen results.

### Final frozen DDR test: selected operating points

All rows use fusion weight 0.5 and threshold 0.5; random is the mean of five frozen seed-specific pooled results. Dice is pooled pixel Dice, lesion sensitivity uses one-to-one 8-connected lesion matching, and FP/image is unmatched predicted components per image.

| Method | Budget | Dice | Lesion sensitivity | FP/image |
| --- | ---: | ---: | ---: | ---: |
| Coarse only | 0 | 0.26738 | 47.48% | 10.498 |
| Exhaustive equal fusion | all | **0.29099** | **50.56%** | 11.373 |
| Probability | 25 | 0.28539 | 47.82% | 10.227 |
| Uncertainty | 25 | **0.28579** | 47.62% | 10.182 |
| V0 | 25 | 0.27563 | 48.36% | 10.116 |
| V4b | 25 | 0.27385 | 47.33% | 9.804 |
| Hybrid | 25 | 0.27592 | 47.43% | **9.756** |

![DDR held-out Dice versus patch budget](docs/assets/ddr_dice_vs_budget.png)

[*PDF version*](docs/assets/ddr_dice_vs_budget.pdf) · Full metric tables, bootstrap comparisons, FROC interpretation, and all budgets are in [the frozen DDR results](docs/final_evaluation_results.md). The prespecified learned comparison was hybrid K=5 versus uncertainty K=5: Dice difference −0.00660 (nominal 95% CI [−0.01182, −0.00179]); it did not demonstrate an overall learned-selector advantage.

### External IDRiD test

| Method | Budget | Dice | Lesion sensitivity | FP/image |
| --- | ---: | ---: | ---: | ---: |
| Coarse only | 0 | **0.3598** | 36.31% | 6.407 |
| Exhaustive equal fusion | all | 0.2434 | 36.77% | 9.111 |
| Random | 5 | 0.3559 | **36.42%** | 6.763 |
| Uncertainty | 5 | 0.3103 | 33.18% | **5.741** |
| V0 | 5 | 0.3439 | 34.56% | 6.148 |
| V4b | 5 | 0.3482 | 34.65% | 6.444 |
| Hybrid | 5 | 0.3262 | 34.10% | 6.037 |

![DDR and IDRiD Dice shown separately](docs/assets/cross_dataset_dice.png)

[*PDF version*](docs/assets/cross_dataset_dice.pdf) · IDRiD comparisons show relative degradation among selectors, not evidence that refinement improves over coarse-only. See [external IDRiD evaluation](docs/external_idrid_evaluation.md).

### Development, efficiency, and exploratory diagnostics

| Question | Evidence | Finding |
| --- | --- | --- |
| Can benefit ranking improve? | OOF ablation | V4b achieved OOF standalone benefit@5/@10/@25 of **0.490/0.377/0.178**, strongest expanded model at K=5/10. |
| Did it transfer to final segmentation? | DDR validation and frozen test | No consistent gain: DDR-test V4b Dice was 0.27385 and uncertainty 0.28579 at K=25. |
| What is the DDR quality–efficiency trade-off? | Uncached RTX 2080 Ti benchmark | Uncertainty K=25: 100.40 ms/image, median 90.91 ms, 4.843× speedup versus exhaustive; V4b/hybrid were slower than exhaustive. |
| Does FOV filtering explain the gap? | Post-hoc caches and DDR validation | DDR K=25 zero-FOV rates: V0 18.42%, V4b 24.50%, hybrid 23.72%; filtering/refilling did not consistently improve Dice. |

![DDR quality–runtime trade-off](docs/assets/ddr_quality_runtime_tradeoff.png)

[*PDF version*](docs/assets/ddr_quality_runtime_tradeoff.pdf) · Runtime is measured **only on DDR**. FOV-Skip and Benefit-Gate reduce cached patches in an exploratory validation reconstruction; they do **not** establish deployment latency savings. See [MLP development](docs/mlp_selector_experiments.md), [DDR results](docs/final_evaluation_results.md), and [FOV analysis](docs/experiments/fov_selection_analysis.md).

## Qualitative results

The following purposively selected examples illustrate observed behaviours; they are not representative estimates of aggregate performance. Green/red/blue marks lesion-level one-to-one matched TP / FP / FN components. A 7 × 7 display-only dilation improves visibility of microscopic lesions; it does not alter predictions or metrics.

![Qualitative segmentation comparison: TP preservation, high-FP failure, and external degradation](docs/assets/qualitative_segmentation_comparison.png)

*Purposively selected frozen-cache crops: DDR `20170506085734414` illustrates TP preservation, DDR `007-4850-300` a high-FP failure, and IDRiD `IDRiD_63` refinement degradation. TP/FP/FN are one-to-one lesion matches; display-only 7 × 7 dilation does not alter predictions or metrics.*

[*PDF version*](docs/assets/qualitative_segmentation_comparison.pdf)

![Actual frozen K=5 patch selections](docs/assets/qualitative_patch_selection.png)

*Actual frozen K=5 uncertainty, V0, V4b, and hybrid candidate boundaries. GT markers are display-dilated for readability; genuine background selections and diagnostic-RGB zero-FOV counts are retained rather than corrected.*

[*PDF version*](docs/assets/qualitative_patch_selection.pdf)

The complete qualitative inventory and appendix panels remain in the OneDrive/output archive; regenerate them with [`scripts/generate_qualitative_figures.py`](scripts/generate_qualitative_figures.py) after restoring the listed cache records.

## Repository structure

```text
microaneurysm-segmentation/
├── configs/                         # Dataset, experiment, selector configurations
├── data/splits/{ddr,idrid}/         # Tracked split manifests (images are ignored)
├── src/
│   ├── data_processing/             # Loaders, resize/pad, coordinates, patch/FOV caches
│   ├── models/                      # Coarse U-Net, Patch U-Net, selector MLP
│   ├── selection/                   # Features, benefit target, ranking strategies
│   ├── evaluation/                  # Metrics, merging, full-image evaluation
│   ├── training/                    # Model/selector training helpers
│   └── pipeline.py                  # End-to-end integration
├── scripts/                         # Evaluation and figure-generation entry points
├── docs/{assets,experiments,report}/# README figures, analyses, report resources
├── outputs/                         # Ignored saved results/figures/checkpoints
└── predictions/                     # Ignored frozen prediction caches
```

Important final entry points are `scripts/compare_cached_selectors.py`, `scripts/benchmark_frozen_selectors.py`, `scripts/generate_final_figures.py`, `scripts/generate_qualitative_figures.py`, and `scripts/generate_paper_qualitative_composites.py`. `docs/pipeline_usage.md` and `scripts/generate_fixed_selector_targets.py` are preserved for research history but contain superseded 50/100/200-budget or smoke-target workflows; do not use them for final results.

## OneDrive research artifacts

**Shared archive:** The link is available in the final report with viewing access to users in CUHK-Shenzhen.

```text
DDA4220-Microaneurysm/
├── checkpoints/
├── data/
├── figures/
└── outputs/
```

| OneDrive folder | Contents | Local placement / workflows enabled |
| --- | --- | --- |
| `checkpoints/` | Final coarse, Patch U-Net, V0, V4b, OOF model pairs, and selector histories. | Restore to exact `outputs/...` paths in [the artifact manifest](docs/report/artifact_backup_manifest.md). Needed for GPU inference, selector scoring, and qualitative reconstruction. |
| `data/` | Licensed raw DDR/IDRiD images and masks, plus permitted provenance. | Restore under ignored `data/raw/` following [the data guide](docs/data.md). Needed for preprocessing and GPU inference; never commit. |
| `figures/` | Publication PDFs/PNGs, qualitative composites, and tables where available. | Small tracked README copies live in `docs/assets/`; archive the complete output set here. |
| `outputs/` | Frozen DDR/IDRiD summaries, runtime records, OOF features/benefits, FOV outputs, and optional caches. | Restore to ignored `outputs/`; full prediction caches belong under ignored `predictions/`. Required for figure regeneration and cached analyses. |

The [artifact backup manifest](docs/report/artifact_backup_manifest.md) is authoritative for exact relative paths, availability, priorities, missing OOF Patch U-Net artifacts, and recovery commands. It does **not** assert that every archive item has already been uploaded.

## Reproduction guide

These commands are checked against current script interfaces. They reuse saved artifacts; do not retrain, tune thresholds, or change the frozen protocol for final reporting.

### Environment and data

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install the platform-appropriate PyTorch build separately. Restore raw data to `data/raw/`, checkpoints/results to the manifest's repository-relative paths, then validate layout without regenerating split manifests:

```bash
python -m src.data_processing.validation
```

### GPU inference / frozen evaluation

GPU inference requires the raw data and four frozen checkpoints. This setup-only cache command performs no inference:

```bash
python scripts/cache_baseline_predictions.py \
  --coarse-checkpoint outputs/coarse_unet/final_checkpoints/best_dice.pt \
  --patch-checkpoint outputs/patch_unet/best.pt \
  --dataset-root data/raw --dataset ddr --split test \
  --output-dir predictions/ddr_test_final_frozen --device cuda \
  --patch-size 256 --stride 128 --estimate-only
```

For frozen cached evaluation after validated cache records are available:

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

Runtime is measured only by the DDR-only GPU script [`scripts/benchmark_frozen_selectors.py`](scripts/benchmark_frozen_selectors.py), which must be separately authorised. Do not infer deployment latency from cached analysis.

### CPU-only figures and qualitative reconstruction

Figure generation reads saved outputs; it does not run inference:

```bash
python scripts/generate_final_figures.py
```

Qualitative reconstruction requires selected cached records, original RGB images, and V0/V4b checkpoints:

```bash
python scripts/generate_qualitative_figures.py \
  --ddr-cache predictions/ddr_test_final_frozen \
  --idrid-cache predictions/idrid_test_frozen_cache \
  --output-dir outputs/final_figures/qualitative

python scripts/generate_paper_qualitative_composites.py
```

[`scripts/analyze_selector_fov.py`](scripts/analyze_selector_fov.py) and [`scripts/evaluate_fov_filtering.py`](scripts/evaluate_fov_filtering.py) are exploratory cached analyses, not frozen test evaluation.

## Documentation and team contributions

| Area | Owner | Primary references |
| --- | --- | --- |
| Coarse segmentation | Clementine | [interfaces](docs/interfaces.md), [final DDR results](docs/final_evaluation_results.md) |
| Patch refinement | Melinda | [data/patch conventions](docs/data.md), [final DDR results](docs/final_evaluation_results.md) |
| Learned selector and qualitative/FOV analysis | Catherine | [MLP development](docs/mlp_selector_experiments.md), [paper notes](docs/report/learned_selector_paper_notes.md), [FOV analysis](docs/experiments/fov_selection_analysis.md) |
| Data preparation, integration, frozen evaluation | Kaylinn | [data guide](docs/data.md), [frozen protocol](docs/frozen_test_protocol.md), [external IDRiD evaluation](docs/external_idrid_evaluation.md) |
