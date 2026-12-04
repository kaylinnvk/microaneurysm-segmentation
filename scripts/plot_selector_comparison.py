"""Read-only plots combining cached heuristic and completed oracle CSVs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def rows(path: Path, label: str, oracle: bool) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        result = []
        for row in csv.DictReader(handle):
            row["method"] = row.get("selector", label) if label == "heuristic" else label
            row["oracle"] = oracle
            for key in ("fusion_alpha", "requested_budget", "dice", "lesion_sensitivity", "false_positives_per_image", "candidate_fraction", "positive_pixel_coverage"):
                if row.get(key) not in (None, ""):
                    row[key] = float(row[key])
            result.append(row)
        return result


def plot(data: list[dict], metric: str, x: str, output: Path) -> None:
    plt.figure()
    for alpha in sorted({r["fusion_alpha"] for r in data}):
        subset = [r for r in data if r["fusion_alpha"] == alpha and r.get(metric) not in (None, "") and r.get(x) not in (None, "")]
        for method in sorted({r["method"] for r in subset}):
            group = [r for r in subset if r["method"] == method]
            if not group:
                continue
            style = "--" if group[0]["oracle"] else "-"
            points = []
            for value in sorted({r[x] for r in group}):
                values = [r[metric] for r in group if r[x] == value]
                points.append((value, float(np.mean(values)), float(np.std(values))))
            plt.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points], fmt=f"{style}o", capsize=2, label=f"a={alpha:g} {method}")
    plt.xlabel("Fraction of candidate patches" if x == "candidate_fraction" else "Patch budget")
    plt.ylabel(metric.replace("_", " "))
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(output, dpi=160); plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heuristics", required=True, type=Path)
    parser.add_argument("--coverage-oracle", type=Path, nargs="+"); parser.add_argument("--dice-gain-oracle", type=Path, nargs="+")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    data = rows(args.heuristics, "heuristic", False)
    for path in args.coverage_oracle or []: data += rows(path, "coverage oracle", True)
    for path in args.dice_gain_oracle or []: data += rows(path, "dice-gain oracle", True)
    # Existing alpha-0.5 oracle CSVs are known uniform-only; reject mixed settings.
    for row in data:
        if row.get("overlap_weight") not in (None, "", "uniform"):
            raise ValueError("only uniform-overlap comparison inputs are compatible")
    for metric, name in (("dice", "dice_vs_budget.png"), ("lesion_sensitivity", "lesion_sensitivity_vs_budget.png"), ("false_positives_per_image", "false_positives_vs_budget.png"), ("positive_pixel_coverage", "candidate_coverage_vs_budget.png")):
        plot(data, metric, "requested_budget", args.output_dir / name)
    plot(data, "dice", "candidate_fraction", args.output_dir / "dice_vs_candidate_fraction.png")


if __name__ == "__main__":
    main()
