# Exploratory FOV Selection Analysis

## Scope and status

This is a post-hoc diagnostic analysis, not part of the frozen DDR held-out test protocol. It uses saved prediction caches, frozen selector checkpoints, and original RGB images; it does not run either U-Net, change a checkpoint, filter the frozen candidate grid, tune a threshold, or measure latency. The FOV-filtering ablation is on the DDR validation split (`n=149`) and must not be mixed with the frozen DDR test (`n=225`) or external IDRiD test (`n=27`) results.

Numerical source artifacts are `outputs/fov_audit/{ddr,idrid}/` and `outputs/exploratory_fov_filtering/ddr_valid/`. The latter has `alpha=0.5`, threshold `0.5`, uniform patch reconstruction, K in `{5,10,25}`, and the saved V0/V4b checkpoints.

## Methodology

The approximate FOV is the repository's native-RGB heuristic `max(R,G,B) > 13`. It is diagnostic only in the audit. For the validation ablation it is applied after each frozen selector produces its original stable ranking:

- **Original:** the frozen top-K prefix.
- **FOV-1:** retain patches with nonzero FOV overlap and refill from the unchanged ranking.
- **FOV-10:** retain patches with at least 10% FOV overlap and refill from the unchanged ranking.
- **FOV-Skip:** remove zero-FOV members of the original top-K prefix without replacement.
- **Benefit-Gate:** for V0/V4b only, retain patches with nonzero FOV overlap and frozen raw predicted benefit greater than zero, up to K.

Random uses the five saved image-specific seeds. Probability, uncertainty, V0, V4b, and hybrid use their production frozen ranking logic. Cached per-patch probabilities are reconstructed with the standard final fusion settings solely to calculate the reported segmentation outcomes.

## Background-selection audit

At K=25, the DDR held-out-test zero-FOV patch rates were 18.42% for V0, 24.50% for V4b, 23.72% for hybrid, and 1.10% for uncertainty. The corresponding IDRiD external-test rates were lower: 9.78%, 3.56%, 1.78%, and 0.00%. This is shown in `appendix_fov_background_selection_rates` and Table `exploratory_fov_selection_audit`.

The audit's Dice-improvement associations do not support a simple causal account. For example, DDR K=25 Pearson correlations between selected zero-FOV fraction and per-image Dice improvement were -0.055 (V0), -0.107 (V4b), and -0.099 (hybrid); on IDRiD they were +0.234, +0.175, and +0.181, respectively. These descriptive correlations differ in direction and use small external-split samples; they do not show that background selection explains the learned-selector performance gap.

## DDR validation FOV-filtering ablation

The validation ablation preserves the same frozen predictions and ranking order, but reports what would happen under post-hoc eligibility rules. At K=25, FOV-1/FOV-10 had negative mean paired Dice changes relative to original selection: V0 -0.0134/-0.0131, V4b -0.0137/-0.0131, and hybrid -0.0111/-0.0168. Thus, refilling only with more-retinal patches did not improve the saved validation outcomes.

FOV-Skip leaves the reconstruction unchanged whenever removed patches contribute only coarse-equivalent regions, while reducing cached patch work. At K=25 it avoided, on average, 5.46 patches/image for V0, 7.03 for V4b, and 6.54 for hybrid, with zero mean paired Dice change in the saved output. Benefit-Gate avoided 9.26 patches/image for V0 and 12.21 for V4b, but had mean paired Dice changes of -0.0031 and -0.0090, respectively. These are patch-count reductions in cached reconstruction, **not measured deployment latency savings**.

Pooled K=25 Dice illustrates the same pattern: V0 original/FOV-Skip/Benefit-Gate was 0.4333/0.4333/0.4349; V4b was 0.4321/0.4321/0.4289; and hybrid original/FOV-Skip was 0.4345/0.4345. Pooled and mean paired Dice use different aggregation, so the pooled V0 gate value should not be interpreted as contradicting its negative mean paired change.

## Statistical comparisons

`exploratory_fov_filtering_paired_changes` contains paired, image-level mean differences for Dice, lesion sensitivity, FP/image, actual patch count, and FOV overlap against each method's original top-K. No confidence intervals, permutation tests, or multiplicity-adjusted p-values were saved for this post-hoc ablation; therefore the reported paired changes are descriptive rather than claims of statistical significance. The saved FOV audit correlations are likewise descriptive.

## Limitations and implications

- The RGB-threshold FOV is an approximation; it can classify dark retinal border pixels as background and does not encode image quality.
- This was a validation-only intervention selected after inspecting frozen cache behavior. It is not a new final test protocol and must not replace the frozen held-out results.
- A patch outside the estimated FOV can be genuinely selected by a learned ranker because rankings and stable tie behavior are unchanged; it is not necessarily a plotting or coordinate error.
- Background eligibility alone did not consistently improve Dice. The evidence therefore does not establish background selection as the cause of the limited transfer from standalone-benefit ranking to final segmentation quality.
- FOV-Skip and Benefit-Gate report fewer cached patch reconstructions only. End-to-end latency would require a separate uncached deployment benchmark.

The results motivate future training-time or candidate-generation research, but do not justify test-set tuning or a claim that FOV filtering improves the frozen system.
