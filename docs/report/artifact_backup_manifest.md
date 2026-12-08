# Final-submission artifact backup manifest

**Audit date:** 8 December 2026. **Scope:** archival planning only; no artifact was moved, downloaded, deleted, committed, or merged by this audit. Sizes are local on-disk totals rounded to two decimals and are `unknown` where the item is absent locally. `GitHub` means source/provenance only, never raw data, checkpoint binaries, `outputs/`, `artifacts/`, or `predictions/`.

## 1. Merge-readiness audit: `feat/mlp-selector-investigation` -> `main`

The checked-out branch is `feat/mlp-selector-investigation` at `6a267bf`; it matches `origin/feat/mlp-selector-investigation` and is ahead of `main` by the selector, frozen-evaluation, FOV, figure, and documentation commits listed by `git log main..HEAD`. `git diff --check main...HEAD` reports only trailing whitespace in three documentation files (`docs/{mlp_selector_experiments,final_evaluation_results,external_idrid_evaluation}.md`), not a merge conflict. A simulated merge tree could not be completed because this workspace lacks permission to add temporary objects under `.git/objects`; this is an environment limitation, not evidence of a conflict. Re-run `git merge-tree main feat/mlp-selector-investigation` in a normal writable clone before merging.

### Items requiring review before any merge

| Finding | Evidence | Required action (do not perform in this audit) |
|---|---|---|
| Working tree is dirty | Modified: `docs/report/final_report_outline.md`, `scripts/generate_final_figures.py`; untracked: FOV notes, paper notes, qualitative scripts, and `predictions/`. | Review/commit the intended documentation and scripts separately; never add `predictions/`. |
| Historical test-output deletion | Branch removes many tracked `.pytest-tmp/` and one `.pytest-temp/` files while `.gitignore` adds ignore rules. | Confirm this cleanup is intended. It should be a separate, reviewable cleanup commit, not hidden in a scientific-results merge. |
| Generated/large files | `.gitignore` correctly ignores `/outputs/`, `/artifacts/`, `/data/raw/`, checkpoints, and cache directories. Local predictions total 1.28 GB. | Keep ignored. Archive in OneDrive; include only small selected submission outputs in the ZIP. |
| Outdated/development entry points | `scripts/evaluate_selector.py` and `docs/pipeline_usage.md` show 50/100/200 budgets; `generate_fixed_selector_targets.py` creates non-OOF smoke data; `evaluate_coarse.py` is explicitly legacy. | Retain for reproducibility, label development/legacy in docs, and do not cite them as the final frozen protocol. |
| Final code additions | Frozen evaluators, runtime benchmark, figure/FOV scripts, selector and cache logic are branch changes. | Retain and test from a clean checkout after reconciliation. |

Recommended merge gate: (1) commit/review the currently untracked report/qualitative files, (2) separate `.pytest-tmp` cleanup, (3) resolve trailing whitespace if desired, (4) run merge-tree and the relevant tests from a writable clean clone, then merge through normal review. No source conflict was observed in the read-only diff, but a conflict-free merge is not yet verified because of the `.git/objects` permission failure.

## 2. Artifact inventory and destinations

Priority: **P0** indispensable for reproducing reported frozen results; **P1** development provenance or useful reanalysis; **P2** optional/large cache. `Submission ZIP` means include a compact copy or selected files, not the entire directory.

| Artifact / exact path | Local availability and size | Purpose | Priority | Destination |
|---|---|---|---|---|
| `outputs/coarse_unet/final_checkpoints/best_dice.pt` plus `history.csv`, `settings.yaml`, `README.md` | Present; checkpoint 20.84 MB; directory 40.10 MB | Final frozen Coarse U-Net and provenance | P0 | OneDrive; selected checkpoint/settings in ZIP; not GitHub |
| `outputs/patch_unet/best.pt` | Present; 5.61 MB; `outputs/patch_unet/` 11.23 MB | Final frozen Patch U-Net | P0 | OneDrive; checkpoint in ZIP; not GitHub |
| `outputs/selector/selector_best.pt` | Present; 0.01 MB | Final V0 selector (scaler/schema embedded) | P0 | OneDrive and ZIP; not GitHub |
| `outputs/selector/expanded_variants/v4b/seed_43/best.pt` | Present; <0.01 MB | Final V4b selector | P0 | OneDrive and ZIP; not GitHub |
| `artifacts/oof_coarse/{fold-0,fold-1,fold-2,fold-3,fold-4,selector-validation}/best_dice.pt` | Present; six x 20.84 MB (about 125.0 MB total) | Six OOF coarse models | P0 | OneDrive; not ZIP unless space permits; not GitHub |
| `/124040046/memberD_oof_20261202_corrected/runs/patch/{fold-0,fold-1,fold-2,fold-3,fold-4,selector-validation}/best.pt` | **Missing locally; size unknown** | Six OOF Patch U-Net counterparts; complete the six OOF model pairs | P0 | Recover to OneDrive; not GitHub; omit from compact ZIP if too large |
| `/124040046/memberD_oof_20261202_corrected/runs/coarse/{fold-0,fold-1,fold-2,fold-3,fold-4,selector-validation}/best_dice.pt` | Local mirror exists under `artifacts/oof_coarse/`; verify hashes against remote | Authoritative AIStation OOF coarse sources/log provenance | P0 | OneDrive |
| `/124040046/memberD_oof_20261202_corrected/oof_folds.json`, `ddr_train_paths.csv`, `OOF_preprocessing.txt` | Present locally under `artifacts/oof_coarse/`; directory 125.24 MB | Fold membership, image paths and preprocessing provenance | P0 | GitHub copy of non-sensitive manifests if permitted; OneDrive; ZIP |
| `outputs/selector/benefits_ddr_train.npz` and `.json` | Present; 2.21 MB plus sidecar | Original 7-feature OOF benefit dataset | P0 | OneDrive and ZIP; not GitHub |
| `outputs/selector/benefits_ddr_train_expanded_v4.npz` and `.json` | Present; 3.30 MB plus sidecar | Expanded V4 OOF feature/benefit dataset | P0 | OneDrive and ZIP; not GitHub |
| `outputs/selector/benefits_ddr_train_expanded_v4.npz.parts/` | Present within `outputs/selector/`; size included in 18.42 MB selector total | Resumable-generation shards | P1 | OneDrive only |
| `outputs/selector/expanded_variants/{v4a,v4b,v4c}/seed_{42,43,44}/{best.pt,history.json}` | Present; selector tree 18.42 MB | Feature-ablation checkpoints and training histories | P1 | OneDrive; selected summary/history in ZIP; not GitHub |
| `outputs/selector_variants_20261204/` and original V1--V3 checkpoint locations | Results directory present (0.09 MB); V1--V3 `best.pt` files **not found locally** | Objective/checkpoint ablation provenance | P1 | Recover checkpoints if AIStation has them; OneDrive |
| `outputs/selector/{expanded_variant_analysis,combined_shift_v0_v4}/` | Present within 18.42 MB selector tree | V4 seed analyses, corrected OOF-to-DDR ranking and candidate shards | P1 (shards P2) | OneDrive; summaries/CSVs in ZIP; shards OneDrive only |
| `outputs/{selector_diagnostics_20261204,selector_diagnostics_v2_20261204,selector_variant_analysis_20261204,oof_feature_preflight_20261205}/` | Present; 0.15/0.16/0.34/0.01 MB | OOF diagnosis and regeneration checks | P1 | OneDrive; reports in ZIP |
| `outputs/{ddr_valid_analysis_fusion_cpu_20261204,ddr_valid_v4a_seed_43,ddr_valid_v4b_seed_43,ddr_valid_v4c_seed_42,ddr_valid_v4b_uncertainty_hybrid}/` | Present; 0.47/0.01/0.01/0.01/4.27 MB | DDR validation development, transfer, and hybrid sweep | P1 | OneDrive; final summaries in ZIP |
| `outputs/ddr_test_frozen_baselines_corrected/` and `outputs/ddr_test_frozen_{v0,v4b_hybrid}/` | Present; 0.35/9.76/3.86 MB | Frozen DDR test summaries, per-image states, FROC/PR inputs | P0 | OneDrive; summaries/tables in ZIP; not GitHub |
| `outputs/ddr_test_frozen_runtime_v2/` | Present; 3.27 MB | Corrected uncached DDR runtime benchmark | P0 | OneDrive; `run.json`/summary in ZIP |
| `outputs/idrid_test_frozen_{baselines,v0,v4b_hybrid}/` | Present; 0.21/1.13/0.37 MB | External IDRiD frozen results | P0 | OneDrive; summaries/tables in ZIP |
| `outputs/fov_audit/{ddr,idrid}/` | Present; 11.46 MB | Post-hoc frozen-cache FOV audit | P1 | OneDrive; aggregate CSVs/plots in ZIP appendix only |
| `outputs/exploratory_fov_filtering/ddr_valid/` | Present; 22.78 MB | DDR-validation FOV filtering/FOV-Skip/Benefit-Gate results | P1 | OneDrive; aggregate CSVs/plots in ZIP appendix only |
| `outputs/final_figures/` | Present; 40.29 MB | Publication figures, PDFs/300-DPI PNGs and manifest | P0 | OneDrive and ZIP; regeneration scripts/docs on GitHub |
| `outputs/final_figures/main/main_qualitative_{segmentation_comparison,patch_selection}.{pdf,png}` | Present within final figures | Main paper composites | P0 | OneDrive and ZIP |
| `outputs/final_figures/qualitative/` | Present within final figures | Appendix full-image/zoom/selection panels | P1 | OneDrive; selected appendix files in ZIP |
| `outputs/final_tables/` | Present; 0.08 MB | Markdown/LaTex paper tables | P0 | GitHub, OneDrive, ZIP |
| `outputs/{ddr_test_final_results.zip,ddr_test_baselines_corrected.zip,ddr_test_frozen_runtime_v2.zip,idrid_test_final_results.zip,ddr_valid_v4.zip,ddr_valid_v4b_uncertainty_hybrid.zip}` | Present; all small (about 5 MB combined) | Delivered archive copies used to populate local outputs | P1 | OneDrive; optional ZIP provenance bundle |
| `outputs/{fov_audit_results.tar.gz,fov_filtering_valid_results.tar.gz}` | Present; about 4 MB combined | Delivered exploratory archive copies | P1 | OneDrive |
| `predictions/ddr_test_final_frozen/` | Present but intentionally partial local cache; 914.07 MB | Cached frozen DDR probabilities for qualitative/reconstruction work | P2 | OneDrive only; not GitHub/ZIP |
| `predictions/idrid_test_frozen_cache/` | Present but intentionally partial local cache; 367.86 MB | Cached external predictions for qualitative work | P2 | OneDrive only; not GitHub/ZIP |
| Full AIStation prediction caches beyond the local partial records | **Not verified locally** | Re-run-free reconstruction/reanalysis archive | P2 | Recover to OneDrive only if storage allows |
| `data/splits/{ddr,idrid}/{train,valid,test}.csv` | Present; 0.10 MB total | Dataset identities and reproducible splits | P0 | GitHub, OneDrive, ZIP |
| `configs/{data,experiment,selector}.yaml` | Present; <0.01 MB | Training/evaluation configuration | P0 | GitHub, OneDrive, ZIP |
| `pyproject.toml`, `README.md`, `docs/`, `src/`, `scripts/`, `tests/` | Present; source-controlled | Code, dependencies, protocol, reports and tests | P0 | GitHub; snapshot in ZIP |
| `docs/benchmarks/member_c_titan_rtx.json` | Present | Patch U-Net benchmark environment/provenance | P1 | GitHub, OneDrive, ZIP |
| Exact AIStation environment lock/export (`pip freeze`, conda YAML, CUDA/PyTorch build) | **Missing as a dedicated repository artifact** | Environment-level reproducibility | P0 | Recover to OneDrive and ZIP; add a text export to GitHub only after secret review |
| Raw DDR/IDRiD images and masks (`data/raw/`, `data/external/`) | Not inventoried; intentionally ignored | Licensed/source data, not a submission payload | P0 provenance, not P0 copy | Keep under approved data storage/OneDrive only if permitted; never GitHub/ZIP |

### Essential versus optional caches

The P0 checkpoint, split, configuration, results-summary, figure, and source artifacts are the minimum reproducibility package. Prediction caches, candidate shards, `.npz.parts`, raw data, and full per-image records are valuable but optional for a compact submission because they are large and/or data-governed. Preserve them in OneDrive before AIStation expiry where allowed; do not place them in GitHub or the final ZIP. Current `.gitignore` already correctly covers `/outputs/`, `/artifacts/`, `/data/raw/`, checkpoint extensions, and prediction caches should remain untracked.

## 3. AIStation recovery commands for missing or remote-only artifacts

The repository documents the OOF plan path but not an SSH hostname/user alias. Replace `AISTATION_USER@AISTATION_HOST` with the team's existing configured endpoint; the remote paths below are exact. Run these only after confirming destination storage and data-sharing permission.

```bash
# On a local shell: create a holding directory first, then recover the six OOF Patch U-Nets.
scp -r AISTATION_USER@AISTATION_HOST:/124040046/memberD_oof_20261202_corrected/runs/patch ./OneDrive/DDA4220_Archive/models/oof_patch

# Preserve the complete OOF plan provenance, including logs and authoritative model pairs.
scp -r AISTATION_USER@AISTATION_HOST:/124040046/memberD_oof_20261202_corrected/{oof_folds.json,runs,logs,selector_model,benefits_ddr_train.npz,benefits_ddr_train.npz.json} ./OneDrive/DDA4220_Archive/oof_plan

# If present there, recover original V1--V3 selector checkpoints and histories rather than recreating them.
scp -r AISTATION_USER@AISTATION_HOST:/124040046/memberD_oof_20261202_corrected/selector_variants_20261204 ./OneDrive/DDA4220_Archive/selector_development
```

Before any broad cache transfer, inspect remote sizes without copying:

```bash
ssh AISTATION_USER@AISTATION_HOST 'du -sh /124040046/memberD_oof_20261202_corrected /PATH/TO/PROJECT/predictions/ddr_test_final_frozen /PATH/TO/PROJECT/predictions/idrid_test_frozen_cache'
```

The final two cache paths are placeholders because the remote repository root was not recorded in the local documentation. Locate it with `pwd` from the AIStation project checkout, substitute that absolute path, and copy caches only to OneDrive. Do not recover them into the Git working tree unless a specific analysis requires them.

For an environment capture on AIStation, save the outputs beside the archive plan (after reviewing for credentials):

```bash
PY=/124040046/.venvs/dda4220/bin/python
"$PY" -m pip freeze > /124040046/memberD_oof_20261202_corrected/environment-pip-freeze.txt
"$PY" -c 'import sys, torch, numpy; print(sys.version); print("torch", torch.__version__); print("numpy", numpy.__version__); print("cuda", torch.version.cuda); print("available", torch.cuda.is_available())' > /124040046/memberD_oof_20261202_corrected/environment-runtime.txt
```

## 4. Proposed OneDrive layout

```text
DDA4220_Microaneurysm_Archive/
  00_manifest_and_checksums/       artifact_backup_manifest.md, SHA256SUMS, environment exports
  01_source_snapshot/              clean source ZIP/tarball at final commit (no outputs/data)
  02_checkpoints_final/            coarse, patch, V0, V4b and their histories/configs
  03_oof_plan/                     oof_folds, six coarse/patch pairs, logs, OOF datasets
  04_selector_development/         V1--V4 histories, diagnostics, corrected ranking outputs
  05_validation_results/           DDR validation and hybrid development summaries
  06_frozen_ddr_test/              baseline/V0/V4b-hybrid/runtime source outputs
  07_external_idrid/               frozen external result outputs
  08_exploratory_fov/              audit and validation-only filtering outputs
  09_figures_tables/               final figures, qualitative panels and final tables
  10_prediction_caches_optional/  DDR and IDRiD cache directories, separated by dataset
  11_data_provenance_only/         split manifests, permitted dataset metadata, license notes
```

Create a SHA-256 manifest after copying each directory; keep checksums with the archive rather than in Git if they name restricted files.

## 5. Minimal final-submission ZIP

```text
DDA4220_submission/
  README.md
  pyproject.toml
  configs/
  data/splits/
  src/
  scripts/                         final evaluators, figure/qualitative/FOV scripts; label legacy scripts
  docs/                            protocol, results, report outline, paper notes, backup manifest
  final_figures/                   main PDF/PNG, selected appendix PDF/PNG, figure_manifest.md
  final_tables/                    Markdown and LaTex tables
  checkpoints/                     best_dice.pt, patch best.pt, V0 best.pt, V4b seed-43 best.pt
  results_summaries/               compact JSON/CSV/Markdown summaries and runtime run.json
  ENVIRONMENT.md                   Python/package/CUDA capture and recovery instructions
```

Exclude raw images/masks unless course policy explicitly permits them, full prediction caches, `.pytest-tmp`, virtual environments, `outputs/` bulk per-image files, remote worktrees, and any secrets. The ZIP should contain enough to inspect the final work and reproduce it when the separately archived datasets/checkpoints are available; OneDrive is the durable home for the complete reproducibility archive.
