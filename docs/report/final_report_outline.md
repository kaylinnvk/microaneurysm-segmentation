# Final report outline

Research question: can learned patch selection improve microaneurysm detection under constrained computation compared with simpler selection strategies?

## 1. Introduction

Motivate microaneurysm detection, costly high-resolution refinement, and selective computation. Frame the project as a systematic study with positive and negative results. Use `main_heldout_dice_vs_budget`.

## 2. Related work

Cover retinal lesion segmentation, coarse-to-fine segmentation, uncertainty selection and learned ranking. Add only verified references.

## 3. Dataset and experimental setup

Describe DDR’s isolated 383/149/225 split, IDRiD’s separate official 27-image external test set, original-resolution evaluation, pooled pixel metrics, lesion sensitivity, and FP/image. Use Tables `frozen_settings`, `main_heldout_results`, and `idrid_external_results`. Never pool datasets.

## 4. Baseline segmentation pipeline

Describe the frozen Coarse U-Net and Patch U-Net, 256×256 native patches, stride 128, uniform aggregation and α=0.5 fusion. Define coarse-only, patch-only and exhaustive references. Use Table `cross_dataset_baselines`.

## 5. Patch selection methods

Define random, probability, uncertainty, V0, V4b and the V4b/uncertainty hybrid. State K=5/10/25, threshold .5, and hybrid weight .75. Explain that deployment selection uses coarse outputs only.

## 6. MLP selector development

Explain the standalone-benefit target, OOF design, V0, V1–V3 objective variants and V4a–V4c feature variants. Use `main_mlp_ablation_summary` and `appendix_oof_vs_ddr_ranking_gap`. Emphasize: V4b improved local standalone-benefit ranking; this is not final segmentation gain.

## 7. DDR final results

Report the 225-image frozen test separately using `main_heldout_dice_vs_budget`, `main_heldout_lesion_sensitivity_vs_budget`, `main_heldout_fp_vs_budget`, and `main_heldout_froc`. Explain baseline FROC curves versus selector operating points. Do not claim a clear learned-selection advantage over simple heuristics.

## 8. External IDRiD evaluation

Report the 27-image external test separately using `main_idrid_dice_vs_budget`, `main_idrid_fp_vs_budget`, `main_idrid_froc`, and `main_cross_dataset_dice`. Explain that this assesses the fixed DDR pipeline with no IDRiD tuning.

## 9. Runtime and efficiency analysis

Use DDR only. Include `main_runtime_vs_budget`, `main_quality_runtime_tradeoff`, and Table `runtime_speedups`. Report mean/median latency and speedup versus exhaustive. State that V4b/hybrid overhead is hardware- and implementation-specific.

## 10. Qualitative error analysis

Use original, truth, thresholded prediction and TP/FP/FN overlay panels only if full-resolution saved prediction masks/cache are recovered. `qualitative_figure_inventory.md` lists metric-based candidates and the current source limitation. Discuss individual cases as examples, not population estimates.

## 11. Discussion

Synthesize that oracle results show refinement potential, morphology improves local benefit ranking, ranking gains transfer weakly to segmentation, and refinement reliability/Patch U-Net false positives are likely bottlenecks. Uncertainty is an important observed comparator, not universally best.

## 12. Limitations

State objective/fusion mismatch, overlap interactions, small external sample, validation-selected hybrid setting, lack of component-level runtime profiling, and unavailable qualitative prediction masks. Do not interpret a CI containing zero as equivalence.

## 13. Conclusion

Answer directly: learned selection improved a local ranking proxy but did not consistently improve final segmentation under the frozen DDR protocol; the external findings reinforce the importance of refinement reliability and distribution shift.

## Appendix / supplement

Include OOF feature-ablation details, hybrid-weight ablation, candidate-count latency, lesion complementarity, full tables, FROC definitions, checkpoint provenance, and recovered qualitative panels.
