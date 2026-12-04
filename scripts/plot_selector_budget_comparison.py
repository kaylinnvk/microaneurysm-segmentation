"""Plot DDR and IDRiD selector results from evaluation CSV files."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
STYLES = {
    "random": ("Random", "#616B76", "o", "--"),
    "probability": ("Coarse probability", "#0072B2", "s", "-"),
    "uncertainty": ("Uncertainty", "#008163", "^", "-."),
    "learned": ("Learned benefit", "#B94400", "D", "-"),
}
DATASETS = {"ddr": "DDR held-out test", "idrid": "IDRiD external test"}
METRICS = (
    ("lesion_sensitivity", "Lesion sensitivity"),
    ("false_positives_per_image", "False positives per image"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_files", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--idrid-fov", type=Path, help="Compare full-image and FOV-restricted IDRiD results",
    )
    args = parser.parse_args()
    inputs = args.csv_files or [
        ROOT / "results/budget_comparison_display_precision.csv"
    ]

    records = {}
    for path in inputs:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                key = (row["dataset"], row["selector"], int(row["budget"]))
                if key in records:
                    parser.error(f"Duplicate comparison {key}")
                records[key] = row
    datasets = DATASETS
    output = args.output or ROOT / "results/budget_curves.pdf"
    if args.idrid_fov is not None:
        datasets = {"idrid": "IDRiD · full image", "idrid_fov": "IDRiD · retinal FOV"}
        output = args.output or ROOT / "results/idrid_fov_budget_curves.pdf"
        records = {key: row for key, row in records.items() if key[0] == "idrid"}
        with args.idrid_fov.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["dataset"] != "idrid":
                    parser.error("--idrid-fov must contain IDRiD comparisons")
                key = ("idrid_fov", row["selector"], int(row["budget"]))
                if key in records:
                    parser.error(f"Duplicate FOV comparison {key}")
                records[key] = row
    budgets = sorted({budget for _, _, budget in records})
    expected = {
        (dataset, selector, budget)
        for dataset in datasets for selector in STYLES for budget in budgets
    }
    if not budgets or records.keys() != expected:
        parser.error("Expected one result per dataset, selector and shared budget")

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharey="row")
    for column, (dataset, title) in enumerate(datasets.items()):
        axes[0, column].set_title(title, fontweight="bold", pad=10)
        for index, (metric, label) in enumerate(METRICS):
            ax = axes[index, column]
            for selector, (name, color, marker, linestyle) in STYLES.items():
                values = [float(records[dataset, selector, k][metric]) for k in budgets]
                ax.plot(
                    budgets, values, label=name, color=color, marker=marker,
                    linestyle=linestyle, linewidth=2, markersize=5,
                )
            ax.set_xticks(budgets)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if column == 0:
                ax.set_ylabel(label)
            if index == 1:
                ax.set_xlabel("Patch budget per image")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1, 0].set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.0, w_pad=2.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Plotted {len(records)} comparisons to {output}")


if __name__ == "__main__":
    main()
