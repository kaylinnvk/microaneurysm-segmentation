"""Run threshold, PR/FROC, complementarity and coverage diagnostics from a cache only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.diagnostics.cached_analysis import (
    PredictionCache,
    candidate_coverage,
    fuse_probabilities,
    lesion_complementarity,
    oracle_select,
    oracle_select_dice_gain,
    precision_recall_curve,
    threshold_sweep,
    weighted_reconstruct,
)
from src.evaluation.metrics import SegmentationMetricsAccumulator


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[.05, .1, .2, .3, .4, .5, .6, .7, .8, .9])
    parser.add_argument("--prediction", choices=("coarse_probs", "patch_probs"), default="patch_probs")
    parser.add_argument("--patch-size", type=int, required=True)
    parser.add_argument("--fusion-alpha", type=float, help="Linear coarse/patch fusion weight.")
    parser.add_argument("--overlap-weight", choices=("uniform", "hann"), default="uniform")
    parser.add_argument("--oracle-budgets", type=int, nargs="*", default=[], help="GT oracle diagnostic only; never a real result.")
    parser.add_argument("--dice-oracle-budgets", type=int, nargs="*", default=[], help="Greedy GT Dice-gain oracle budgets; diagnostic only.")
    parser.add_argument("--lesion-threshold", type=float, help="Defaults to the saved Patch U-Net threshold.")
    args = parser.parse_args()
    cache = PredictionCache(args.cache_dir)
    if not cache.manifest_path.is_file(): raise FileNotFoundError(f"cache manifest not found: {cache.manifest_path}")
    manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
    if manifest.get("cache_version") != 1 or not isinstance(manifest.get("metadata"), dict):
        raise ValueError("cache manifest is invalid or incompatible")
    cache.metadata = manifest["metadata"]
    if args.patch_size != cache.metadata.get("patch_size"):
        parser.error(
            f"--patch-size must match cached provenance ({cache.metadata.get('patch_size')})"
        )
    records = list(cache.iter_records())
    if not records: raise ValueError("no complete validated cache records found")
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    if args.fusion_alpha is not None and not 0 <= args.fusion_alpha <= 1: parser.error("--fusion-alpha must be in [0,1]")
    oracle_alpha = 1.0 if args.fusion_alpha is None else args.fusion_alpha
    lesion_threshold = manifest["metadata"].get("patch_threshold", .5) if args.lesion_threshold is None else args.lesion_threshold
    if not 0 <= lesion_threshold <= 1: parser.error("--lesion-threshold must be in [0,1]")
    # Reconstructing here permits overlap-weight ablations without inference.
    for record in records:
        if args.overlap_weight != "uniform":
            record["patch_probs"], _ = weighted_reconstruct(record["coarse_probs"], record["individual_patch_probs"], record["coordinates"], args.patch_size, args.overlap_weight)
        if args.fusion_alpha is not None:
            record["analysis_probs"] = fuse_probabilities(record["coarse_probs"], record["patch_probs"], args.fusion_alpha)
    prediction_key = "analysis_probs" if args.fusion_alpha is not None else args.prediction
    sweep = threshold_sweep(records, args.thresholds, prediction_key); pr = precision_recall_curve(records, args.thresholds, prediction_key)
    coverage = [{"image_id": r["image_id"], **candidate_coverage(r["target"], r["candidate_coordinates"], args.patch_size)} for r in records]
    complement = [{"image_id": r["image_id"], **lesion_complementarity(r["coarse_probs"], r["patch_probs"], r["target"], lesion_threshold)} for r in records]
    write_csv(output / "threshold_sweep.csv", sweep); write_csv(output / "precision_recall.csv", pr)
    write_csv(output / "candidate_coverage.csv", coverage); write_csv(output / "lesion_complementarity.csv", complement)
    oracle_rows = []
    for budget in args.oracle_budgets:
        if budget < 0: parser.error("--oracle-budgets values must be non-negative")
        accumulator = SegmentationMetricsAccumulator(lesion_threshold)
        for record in records:
            selected = oracle_select(record["target"], record["coordinates"], args.patch_size, budget)
            indices = [record["coordinates"].index(coord) for coord in selected]
            probabilities, _ = weighted_reconstruct(record["coarse_probs"], record["individual_patch_probs"][indices], selected, args.patch_size, args.overlap_weight)
            if args.fusion_alpha is not None:
                probabilities = fuse_probabilities(record["coarse_probs"], probabilities, args.fusion_alpha)
            accumulator.update(probabilities, record["target"])
        oracle_rows.append({"budget": budget, **accumulator.compute()})
    write_csv(output / "oracle_budget.csv", oracle_rows)
    dice_oracle_rows = []
    for budget in args.dice_oracle_budgets:
        if budget < 0: parser.error("--dice-oracle-budgets values must be non-negative")
        accumulator = SegmentationMetricsAccumulator(lesion_threshold)
        for record in records:
            selected = oracle_select_dice_gain(
                record["coarse_probs"], record["individual_patch_probs"],
                record["coordinates"], record["target"], args.patch_size,
                budget, lesion_threshold, oracle_alpha,
                args.overlap_weight,
            )
            indices = [record["coordinates"].index(coord) for coord in selected]
            probabilities, _ = weighted_reconstruct(record["coarse_probs"], record["individual_patch_probs"][indices], selected, args.patch_size, args.overlap_weight)
            if args.fusion_alpha is not None:
                probabilities = fuse_probabilities(record["coarse_probs"], probabilities, args.fusion_alpha)
            accumulator.update(probabilities, record["target"])
        dice_oracle_rows.append({"budget": budget, **accumulator.compute()})
    write_csv(output / "dice_gain_oracle_budget.csv", dice_oracle_rows)
    (output / "summary.json").write_text(json.dumps({"cache_metadata": manifest["metadata"], "images": len(records), "prediction": prediction_key, "overlap_weight": args.overlap_weight, "fusion_alpha": args.fusion_alpha, "lesion_threshold": lesion_threshold, "threshold_sweep": sweep, "oracle_note": "Coverage oracle uses greedy marginal GT-positive pixels; greedy Dice oracle uses cached predictions, merge/fusion rules, and GT. Neither is deployable or globally optimal."}, indent=2), encoding="utf-8")
    plt.plot([r["recall"] for r in pr], [r["precision"] for r in pr], marker="o"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.savefig(output / "precision_recall.png", dpi=160); plt.close()
    plt.plot([r["false_positives_per_image"] for r in sweep], [r["lesion_sensitivity"] for r in sweep], marker="o"); plt.xlabel("False positives/image"); plt.ylabel("Lesion sensitivity"); plt.savefig(output / "froc.png", dpi=160); plt.close()
    print(f"Analyzed {len(records)} cached images into {output}")


if __name__ == "__main__": main()
