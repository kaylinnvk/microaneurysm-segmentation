"""Plot coarse U-Net training history without changing the experiment."""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        default="outputs/coarse_train_20261115_164449_462440",
    )
    args = parser.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run

    history = pd.read_csv(run / "history.csv")
    required = [
        "epoch",
        "train_loss",
        "valid_loss",
        "valid_resized_dice",
    ]

    missing = set(required) - set(history.columns)
    if missing:
        raise ValueError(f"Missing history columns: {sorted(missing)}")

    if history.empty:
        raise ValueError("Training history is empty.")

    history = history.sort_values("epoch").reset_index(drop=True)

    if history["epoch"].duplicated().any():
        raise ValueError("Duplicate epochs found in training history.")

    if not np.isfinite(history[required].to_numpy(dtype=float)).all():
        raise ValueError("History contains non-finite values.")

    best_loss = history.loc[history["valid_loss"].idxmin()]
    best_dice = history.loc[history["valid_resized_dice"].idxmax()]

    output = run / (
        f"training_curves_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        label="Training",
        color="#2563eb",
    )
    axes[0].plot(
        history["epoch"],
        history["valid_loss"],
        label="Validation",
        color="#ea580c",
    )
    axes[0].scatter(
        best_loss["epoch"],
        best_loss["valid_loss"],
        color="#ea580c",
        zorder=3,
    )
    axes[0].annotate(
        f"Lowest validation loss\nEpoch {int(best_loss['epoch'])}",
        xy=(best_loss["epoch"], best_loss["valid_loss"]),
        xytext=(-15, 35),
        textcoords="offset points",
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#555555"},
    )
    axes[0].set(
        title="Training and validation loss",
        xlabel="Epoch",
        ylabel="Weighted BCE + soft Dice loss",
    )
    axes[0].legend()

    axes[1].plot(
        history["epoch"],
        history["valid_resized_dice"],
        color="#15803d",
        label="Validation Dice",
    )
    axes[1].scatter(
        best_dice["epoch"],
        best_dice["valid_resized_dice"],
        color="#15803d",
        zorder=3,
    )
    axes[1].annotate(
        f"Best Dice: {best_dice['valid_resized_dice']:.4f}\n"
        f"Epoch {int(best_dice['epoch'])}",
        xy=(
            best_dice["epoch"],
            best_dice["valid_resized_dice"],
        ),
        xytext=(10, 20),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#555555"},
    )
    axes[1].set(
        title="Resized-resolution validation Dice",
        xlabel="Epoch",
        ylabel="Pooled pixel Dice",
        ylim=(0, 1),
    )

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.set_xlim(
            history["epoch"].min() - 0.5,
            history["epoch"].max() + 0.5,
        )

    fig.suptitle("Coarse U-Net — DDR training and validation")
    fig.text(
        0.5,
        0.01,
        "Dice uses 1024 × 1024 resized masks at threshold 0.5; "
        "it is not lesion sensitivity or original-resolution test performance.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))

    for extension in ("png", "pdf"):
        fig.savefig(
            output / f"training_curves.{extension}",
            dpi=200,
            bbox_inches="tight",
        )
    plt.close(fig)

    print("Epochs plotted:", len(history))
    print(
        "Lowest validation loss:",
        float(best_loss["valid_loss"]),
        "at epoch",
        int(best_loss["epoch"]),
    )
    print(
        "Highest resized validation Dice:",
        float(best_dice["valid_resized_dice"]),
        "at epoch",
        int(best_dice["epoch"]),
    )

    if "train_skipped_updates" in history:
        print(
            "Total skipped updates:",
            int(history["train_skipped_updates"].sum()),
        )

    print("Figures saved to:", output)


if __name__ == "__main__":
    main()