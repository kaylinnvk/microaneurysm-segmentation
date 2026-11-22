import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.models.coarse_unet import CoarseUNet


ROOT = Path(__file__).resolve().parents[1]


def pixel_metrics(tp, predicted, actual):
    denominator = predicted + actual

    # Both masks empty: Dice = 1.
    dice = 2 * tp / denominator if denominator else 1.0

    # Undefined precision/recall are recorded as null in JSON.
    precision = tp / predicted if predicted else None
    recall = tp / actual if actual else None

    return {
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--thresholds", type=float, nargs="+",
        default=[0.1, 0.3, 0.5, 0.7, 0.9],
    )
    args = parser.parse_args()
    if any(not 0 <= t <= 1 for t in args.thresholds):
        parser.error("thresholds must be finite values in [0,1]")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    path = Path(args.checkpoint)
    if not path.is_absolute():
        path = ROOT / path

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CoarseUNet(**checkpoint["settings"]["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    coarse_dataset = RetinalDataset(
        "ddr",
        "valid",
        mode="coarse",
        image_size=tuple(checkpoint["settings"]["image_size"]),
        root=ROOT,
    )
    original_dataset = RetinalDataset(
        "ddr", "valid", mode="original", root=ROOT
    )

    count = len(coarse_dataset)
    if args.limit is not None:
        count = min(count, args.limit)

    thresholds = tuple(dict.fromkeys(args.thresholds))
    totals = {
        threshold: {
            "tp": 0,
            "predicted": 0,
            "actual": 0,
            "dice_sum": 0.0,
            "positive_image_dice_sum": 0.0,
            "positive_images": 0,
        }
        for threshold in thresholds
    }

    label = "full" if count == len(coarse_dataset) else "partial"
    output = path.parent / (
        f"validation_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)

    print("Checkpoint:", path, flush=True)
    print("Saved epoch:", checkpoint["epoch"], flush=True)
    print("Validation images:", count, flush=True)
    print("Outputs:", output, flush=True)

    per_image_path = output / "per_image.csv"

    with per_image_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "threshold",
                "true_positive_pixels",
                "false_positive_pixels",
                "false_negative_pixels",
                "predicted_pixels",
                "actual_pixels",
                "dice",
                "precision",
                "recall",
            ],
        )
        writer.writeheader()

        with torch.inference_mode():
            for index in tqdm(range(count), desc="Original-resolution valid"):
                coarse = coarse_dataset[index]
                original = original_dataset[index]

                if coarse["image_id"] != original["image_id"]:
                    raise RuntimeError("Image IDs do not match.")

                logits = model(coarse["image"][None].to(device))
                coarse_probs = logits.float().sigmoid()[0].cpu()

                probability = restore_probability_map(
                    coarse_probs, coarse["metadata"]
                ).squeeze(0).numpy()

                truth = original["mask"].squeeze(0).numpy() > 0

                if probability.shape != truth.shape:
                    raise RuntimeError("Prediction/mask dimensions differ.")
                if not np.isfinite(probability).all():
                    raise RuntimeError("Non-finite probabilities.")

                actual = int(np.count_nonzero(truth))

                for threshold in thresholds:
                    prediction = probability > threshold
                    predicted = int(np.count_nonzero(prediction))
                    tp = int(np.count_nonzero(prediction & truth))
                    metrics = pixel_metrics(tp, predicted, actual)

                    record = totals[threshold]
                    record["tp"] += tp
                    record["predicted"] += predicted
                    record["actual"] += actual
                    record["dice_sum"] += metrics["dice"]

                    if actual:
                        record["positive_images"] += 1
                        record["positive_image_dice_sum"] += metrics["dice"]

                    writer.writerow({
                        "image_id": original["image_id"],
                        "threshold": threshold,
                        "true_positive_pixels": tp,
                        "false_positive_pixels": predicted - tp,
                        "false_negative_pixels": actual - tp,
                        "predicted_pixels": predicted,
                        "actual_pixels": actual,
                        **metrics,
                    })

                handle.flush()

    summary = {
        "checkpoint": str(path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "dataset": "ddr",
        "split": "valid",
        "resolution": "original",
        "images": count,
        "complete_validation": count == len(coarse_dataset),
        "postprocessing": "none",
        "threshold_rule": "probability > threshold",
        "empty_mask_convention": (
            "Dice is 1 when prediction and ground truth are both empty; "
            "undefined precision/recall are null."
        ),
        "results": [],
    }

    print("\nPixel metrics at original resolution:")
    for threshold in thresholds:
        record = totals[threshold]
        pooled = pixel_metrics(
            record["tp"], record["predicted"], record["actual"]
        )
        result = {
            "threshold": threshold,
            "pooled_pixel_dice": pooled["dice"],
            "pooled_pixel_precision": pooled["precision"],
            "pooled_pixel_recall": pooled["recall"],
            "mean_image_dice": record["dice_sum"] / count,
            "positive_images": record["positive_images"],
            "mean_positive_image_dice": (
                record["positive_image_dice_sum"]
                / record["positive_images"]
                if record["positive_images"] else None
            ),
            "true_positive_pixels": record["tp"],
            "false_positive_pixels": (
                record["predicted"] - record["tp"]
            ),
            "false_negative_pixels": (
                record["actual"] - record["tp"]
            ),
        }
        summary["results"].append(result)

        precision = pooled["precision"]
        recall = pooled["recall"]
        precision_text = f"{precision:.4f}" if precision is not None else "N/A"
        recall_text = f"{recall:.4f}" if recall is not None else "N/A"

        print(
            f"Threshold {threshold:.1f}: "
            f"pooled Dice={pooled['dice']:.4f}, "
            f"precision={precision_text}, recall={recall_text}, "
            f"mean image Dice={result['mean_image_dice']:.4f}"
        )

    with (output / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)

    print("\nSaved:", output / "summary.json")
    print("Saved:", per_image_path)
    print("Complete. No dataset or checkpoint files were modified.")


if __name__ == "__main__":
    main()