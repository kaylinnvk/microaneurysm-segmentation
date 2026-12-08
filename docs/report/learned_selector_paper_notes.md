# Learned selector paper notes

This is a compact, self-contained writing reference for Catherine and Kaylinn. It distinguishes selector-development evidence, the frozen DDR held-out evaluation, external IDRiD evaluation, and the later exploratory FOV analyses. The numerical source of truth is the saved result files named in the final section; do not replace their values with values from earlier drafts or caches.

## 1. Final methodology

### Pipeline and deployable selection

For an RGB image, the frozen Coarse U-Net produces a probability map, which is restored to native image resolution. Candidate windows are native 256 x 256 patches on a stride-128 grid. A selector ranks windows from coarse probabilities only; the Patch U-Net is evaluated for the selected top-K windows; overlapping selected patch probabilities are uniformly averaged. If `U_K` is the selected-patch union, the deployed probability is

`p_final(x) = (1 - alpha) p_coarse(x) + alpha p_patch(x), x in U_K`,

and `p_final(x) = p_coarse(x)` outside `U_K`. Final foreground is `p_final >= 0.5`. Unless explicitly describing patch-replacement diagnostics, use alpha = 0.5. Coarse-only is alpha = 0 and exhaustive fusion evaluates every candidate window. Evaluation uses pooled pixel Dice, pooled precision/recall, and 8-connected, one-to-one lesion matching for lesion sensitivity and FP/image.

Random uses deterministic per-image shuffling (seeds 42, 123, 456, 789, 2026). Probability ranks maximum coarse probability in a patch. Uncertainty ranks mean binary entropy. V0 and V4b rank the MLP's predicted local benefit. Hybrid ranks the within-image average of percentile ranks,

`s_hybrid = 0.75 rank(V4b) + 0.25 rank(entropy)`,

with stable input-order ties. It is a fixed validation-selected setting, not a test-tuned one. Selective methods use K = 5, 10, or 25; the carried-forward primary learned comparison is hybrid K=5 versus uncertainty K=5.

### Benefit labels, OOF construction, and training

The development target for a candidate patch `j` is the *standalone lesion-level refinement benefit*

`B_j = (TP_refined - TP_coarse) - lambda_FP (FP_refined - FP_coarse)`, with `lambda_FP = 1`.

Here the candidate's Patch U-Net probability replaces coarse probability only in that patch at threshold 0.5, and lesion TP/FP counts use local one-to-one matching. Thus, positive labels mean helpful standalone replacement, zero means neutral, and negative labels mean harmful replacement. It is not a global Dice-gain target and does not model overlap, joint selection, or alpha=0.5 fusion.

Leakage prevention is central: OOF coarse and Patch U-Net predictions produced labels for images absent from the segmentation-model training and checkpoint-selection data for that image's fold. Five OOF folds covered selector-training images; a separate checkpoint pair covered the selector-validation group. The selector dataset has 383 images / 110,461 candidates, partitioned into 307 selector-training and 76 selector-validation images (20,115 validation candidates). Training normalisation is fit only on selector-training rows and its mean/scale are saved in the checkpoint. The original validation target mix was sparse: 4.87% positive, 86.55% zero, and 8.58% negative.

Both final MLPs are ReLU, no-dropout regressors with an unbounded scalar output and widths input -> 32 -> 16 -> 1. V0 has 7 inputs and 801 parameters: max, mean, standard deviation, p90, fraction above 0.5, mean entropy, and maximum entropy of the coarse patch. V4b has 22 inputs and 1,281 parameters: V0's seven, V4a's p95/p99/entropy>0.6 fraction, and 12 patch-local 8-connected component features (count, mean area, maximum area, and count <=64 pixels at probability thresholds 0.3, 0.5, 0.7). Empty-component statistics are zero. The baseline training procedure is AdamW (lr 1e-3, weight decay 1e-4), batch 256, at most 100 epochs, early stopping patience 10, training-only standardisation, and MSE regression. V0 selects its checkpoint by validation MSE; later MSE variants select by validation mean benefit@5/@10/@25 when specified below.

## 2. Development experiments (Catherine)

The development question was whether learned benefit ranking could allocate limited refinement more effectively than heuristics. Treat this section as *motivation and configuration selection*, not confirmatory evaluation: DDR validation was repeatedly inspected.

**Oracle potential and target distribution.** At K=25, alpha=0.5, the standalone-benefit oracle attained DDR-validation Dice 0.47716 and a greedy global-Dice oracle about 0.55367, versus exhaustive equal fusion about 0.46461. These ground-truth-dependent diagnostics show refinement potential; they are not deployable methods or guaranteed bounds. Sparse labels and the predominance of neutral patches explain why ordinary MSE is a weak proxy for top-K allocation.

**Objective/checkpoint ablations.** V1 kept MSE but selected a checkpoint by mean validation benefit at K=5/10/25; V2 used weighted MSE (positive/zero/negative weights 4/1/2); V3 used within-image pairwise logistic ranking on unequal-label pairs. V1 improved local ranking modestly. V2 did not clearly improve on V1. V3 was the strongest learned *downstream* validation Dice at K=25 (0.43902), but remained below uncertainty (0.46122), supporting the point that better ranking objectives alone did not close the final-quality gap.

**Feature ablations.** V4a added p95, p99, and entropy>0.6 fraction. V4b then added morphology; V4c added two 4x4 spatial-concentration features for high-probability and high-entropy events. V4b was the strongest expanded model for small-budget standalone ranking. This is the basis for carrying V4b forward, not evidence that it consistently improves end segmentation.

| Development selector | Mean OOF standalone benefit @5 / @10 / @25 | Interpretation |
|---|---|---|
| V0 | 0.337 / 0.232 / 0.176 | Seven-feature control. |
| V1 | 0.366+/-0.008 / 0.291+/-0.007 / 0.176+/-0.004 | Checkpoint selection aligned to top-K benefit. |
| V2 | 0.365+/-0.009 / 0.279+/-0.009 / 0.175+/-0.006 | Class weighting did not clearly help. |
| V3 | 0.333+/-0.005 / 0.275+/-0.011 / 0.171+/-0.010 | Ranking loss; scores are not calibrated benefit. |
| V4a | 0.359+/-0.009 / 0.294+/-0.005 / 0.176+/-0.001 | Tail/entropy features added little. |
| **V4b** | **0.490+/-0.007 / 0.377+/-0.004 / 0.178+/-0.007** | Best expanded model at K=5/10; morphology helps local ranking. |
| V4c | 0.458+/-0.033 / 0.371+/-0.005 / 0.174+/-0.007 | No consistent gain and larger K=5 seed variation. |

The corrected OOF-to-DDR-validation diagnostic also found V4b benefit@5 fell from 0.4974 OOF to 0.2081 on DDR validation, but remained above V0 (0.0376 reported at K=5); V4b retained 41.8% of its OOF value versus 11.2% for V0. This supports partial ranking transfer, while distribution shift and changed segmentation checkpoints prevent a causal attribution. In final validation segmentation, V4b K=25 Dice was 0.43205 versus uncertainty 0.46122: standalone ranking quality did not translate reliably through overlapping fusion.

**Hybrid selection.** The validation sweep tried weights 0, .25, .5, .75, and 1. Pure uncertainty had the highest validation Dice at every K. The selected hybrid K=5, w=.75 traded Dice 0.42668 versus uncertainty 0.43196 for lesion sensitivity 49.33% versus 48.75% and FP/image 4.074 versus 4.289. It was retained as a validation-selected, false-positive-oriented learned operating point; it was not selected for maximum Dice.

## 3. Final frozen configurations (shared)

The frozen DDR protocol used Coarse U-Net `outputs/coarse_unet/final_checkpoints/best_dice.pt` and Patch U-Net `outputs/patch_unet/best.pt`; V0 `outputs/selector/selector_best.pt`; and V4b seed 43 `outputs/selector/expanded_variants/v4b/seed_43/best.pt`. Their SHA-256 identities are in `docs/frozen_test_protocol.md`. V0 is the original seven-feature MSE/MSE-selected model; V4b is the 22-feature expanded model, seed 43, carried forward after OOF validation selection. Do not describe V1--V4c representatives as final test configurations.

All frozen evaluation uses 256-pixel/stride-128 native patches, uniform overlap aggregation, alpha=.5, threshold=.5, K={5,10,25}, five random seeds, V4b/uncertainty rank mixing w=.75, and stable ties. DDR has 383/149/225 train/validation/test images; IDRiD uses its official 27-image test set externally. IDRiD used no fine-tuning or threshold optimisation. The supplied audit found no training/model-selection artifacts, but legacy IDRiD results require teammate confirmation before calling the external test strictly untouched.

## 4. Final system evaluation (Kaylinn)

On frozen DDR test (225 images), coarse-only/exhaustive equal-fusion Dice were 0.26738/0.29099. At K=25, probability and uncertainty were the strongest selective Dice results (0.28539 and 0.28579); V0, V4b, and hybrid were 0.27563, 0.27385, and 0.27592. The primary hybrid K=5 comparison against uncertainty had Dice difference -0.00660 (nominal paired 95% CI [-0.01182, -0.00179]), lesion-sensitivity difference -0.098 pp ([-1.001,+0.782]), and FP/image -0.098 ([-0.284,+0.093]). V4b K=5 was secondary/exploratory: Dice -0.00033 ([-0.00943,+0.00929]) and lesion sensitivity +1.029 pp ([+0.133,+1.926]) versus uncertainty. No multiplicity correction was used; a CI containing zero is not equivalence.

DDR runtime is the only measured runtime. Corrected uncached RTX 2080 Ti timing includes coarse inference, candidates, feature extraction/scoring, selected patch inference, and fusion, but excludes disk I/O, checkpoint loading, metrics, logging, and output writes. At K=25, uncertainty was 100.40 ms/image (median 90.91 ms; 4.843x exhaustive speedup) versus exhaustive 486.24 ms (median 442.55 ms); it retained 98.21% of exhaustive Dice. V0 was 106.82 ms (4.552x); V4b 2741.80 ms (0.177x) and hybrid 2817.12 ms (0.173x), both slower than exhaustive because current morphology extraction is expensive. These are implementation/hardware-specific measurements, not general deployment claims.

On external IDRiD (27 images), coarse-only Dice was 0.3598 and exhaustive fusion 0.2434. No selective method exceeded coarse-only. At K=5, V4b (0.3482) and V0 (0.3439) exceeded uncertainty (0.3103), but this comparison does not show refinement is beneficial; it shows less degradation. IDRiD V4b K=5 minus uncertainty Dice was +0.03791 (nominal 95% CI [+0.02216,+0.05613]); its FP/image was higher by 0.704. Keep DDR and IDRiD separate: the latter is external quality evaluation, not runtime evidence and not pooled with DDR.

## 5. Qualitative and exploratory FOV analysis (Catherine)

Main-paper qualitative panels are `outputs/final_figures/main/main_qualitative_segmentation_comparison.{pdf,png}` and `main_qualitative_patch_selection.{pdf,png}`. They purposively show DDR `20170506085734414` (a V4b-only lesion hit), DDR `007-4850-300` (high-FP failure), IDRiD `IDRiD_63` (refinement degradation), and K=5 selections for DDR `007-3873-200`/`20170517104426637`. They are illustrative only. TP/FP/FN use one-to-one lesion matching; 7x7 dilation is display-only. The latter selection image retains genuine background rectangles rather than correcting their positions.

The post-hoc FOV audit uses diagnostic overlap from native RGB `max(R,G,B)>13`, not a trained FOV segmenter. At K=25, zero-FOV selection rates on DDR were V0 18.42%, V4b 24.50%, hybrid 23.72%, uncertainty 1.10%; IDRiD values were lower (9.78%, 3.56%, 1.78%, 0%). DDR correlations between zero-FOV fraction and Dice improvement were small and negative for V0/V4b/hybrid (-.055/-.107/-.099), but positive on IDRiD (+.234/+.175/+.181). These descriptive, split-dependent results do not establish background selection as the cause of the learned-selector performance gap.

The separate post-hoc DDR-validation (`n=149`) filtering ablation left ranks and cached predictions unchanged. At K=25, FOV-1/FOV-10 had negative mean paired Dice changes for V0 (-.0134/-.0131), V4b (-.0137/-.0131), and hybrid (-.0111/-.0168) versus original. FOV-Skip preserved saved pooled Dice while avoiding 5.46 (V0), 7.03 (V4b), and 6.54 (hybrid) cached patches/image. Benefit-Gate avoided 9.26 V0 and 12.21 V4b patches/image, with mean paired Dice changes -.0031 and -.0090. Call these *cached patch-count reductions*, never measured latency savings. This validation-only exploratory intervention neither changes the frozen protocol nor shows that FOV filtering improves final quality.

## 6. Writing allocation, figures, and claims

**Catherine:** write selector target/OOF safeguards, V0--V4c motivations, compact ablation, distribution-transfer caveat, qualitative cases, and the appendix-only FOV material. **Kaylinn:** write frozen datasets/protocol, DDR and IDRiD system outcomes, FROC interpretation, runtime, and primary bootstrap comparison. Cross-reference rather than repeat definitions: Catherine should not restate final test tables; Kaylinn should not retell all ablations.

Main paper: `main_heldout_dice_vs_budget`, `main_heldout_lesion_sensitivity_vs_budget`, `main_heldout_fp_vs_budget`, `main_heldout_froc`, `main_idrid_dice_vs_budget`, `main_idrid_fp_vs_budget`, `main_idrid_froc`, `main_cross_dataset_dice`, `main_cross_dataset_lesion_sensitivity`, `main_runtime_vs_budget`, `main_quality_runtime_tradeoff`, `main_mlp_ablation_summary`, and the two `main_qualitative_*` composites. Appendix: `appendix_oof_vs_ddr_ranking_gap`, feature/hybrid ablations, detailed qualitative panels in `outputs/final_figures/qualitative/`, and all `appendix_fov_*` plots. Use `outputs/final_tables/{frozen_settings,main_heldout_results,idrid_external_results,paired_statistical_comparisons,runtime_speedups,mlp_feature_ablations,ranking_generalization,exploratory_fov_selection_audit,exploratory_fov_filtering_ddr_valid,exploratory_fov_filtering_paired_changes}.md` for tables.

Avoid claims that learned selection consistently improves final segmentation, V4b improves final Dice, uncertainty is universally best, FOV background selection explains the learned-performance gap, patch savings are latency savings, or IDRiD confirms DDR conclusions. Do not call selective points FROC curves, pool DDR and IDRiD, treat oracle results as deployable, or imply that non-significant differences prove equivalence. State explicitly that Patch U-Net/refinement reliability, objective--fusion mismatch, overlap interactions, and distribution shift are plausible limitations, not isolated causes.

**Minimum reporting checklist.** For every final-result comparison, state dataset, image count, K, alpha, threshold, whether metrics are pooled or image-level, and whether random is seed-averaged. Name the reference method for every difference and mark the hybrid K=5 comparison as primary; all other learned comparisons are secondary/exploratory. For FROC, label coarse/exhaustive traces as threshold-sweep curves and all selective methods as threshold=.5 operating points. For timing, give the benchmark hardware and inclusion/exclusion boundaries, and report both mean and median where space permits. For qualitative panels, say that examples were selected to illustrate observed behaviours rather than estimate prevalence.

### Primary source map

- `docs/mlp_selector_experiments.md`: OOF target, ablations, validation/hybrid selection, and development limitations.
- `docs/frozen_test_protocol.md` and `docs/final_evaluation_results.md`: frozen configuration, DDR quality, bootstrap and corrected runtime v2.
- `docs/external_idrid_evaluation.md`: official IDRiD test configuration, results and bootstrap comparisons.
- `docs/experiments/fov_selection_analysis.md`: FOV method, rates, filtering results, and limitations.
- `outputs/ddr_test_frozen_{v0,v4b_hybrid,baselines_corrected}/`, `outputs/idrid_test_frozen_{v0,v4b_hybrid,baselines}/`, and `outputs/ddr_test_frozen_runtime_v2/`: saved frozen source outputs.
- `outputs/fov_audit/{ddr,idrid}/` and `outputs/exploratory_fov_filtering/ddr_valid/`: exploratory per-image and aggregate FOV outputs.

If a number in a prose draft conflicts with these documents/tables, flag it for reconciliation rather than averaging or choosing the more favorable value.
