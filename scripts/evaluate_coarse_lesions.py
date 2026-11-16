"""Evaluate coarse predictions using the patch team's metric definitions."""

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.models.coarse_unet import CoarseUNet


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--metrics-file", required=True,
        help="Trusted team metrics.py containing SegmentationMetricsAccumulator",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.5]
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if any(not 0 <= t <= 1 for t in args.thresholds):
        parser.error("thresholds must be finite values in [0,1]")

    metrics_path = Path(args.metrics_file)
    if not metrics_path.is_absolute():
        metrics_path = ROOT / metrics_path
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Metrics file not found: {metrics_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "team_metrics", metrics_path
    )
    team_metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(team_metrics)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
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

    count = min(
        len(coarse_dataset), args.limit or len(coarse_dataset)
    )
    thresholds = tuple(dict.fromkeys(args.thresholds))
    accumulators = {
        threshold: team_metrics.SegmentationMetricsAccumulator(threshold)
        for threshold in thresholds
    }
    per_image = []

    output = checkpoint_path.parent / (
        f"lesion_validation_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)

    # Preserve the exact metric implementation used.
    (output / "metrics_used.py").write_bytes(metrics_path.read_bytes())

    print("Checkpoint epoch:", checkpoint["epoch"], flush=True)
    print("Images:", count, flush=True)
    print("Outputs:", output, flush=True)

    with torch.inference_mode():
        for index in tqdm(
            range(count),
            desc="Lesion validation",
        ):
            coarse = coarse_dataset[index]
            original = original_dataset[index]

            if coarse["image_id"] != original["image_id"]:
                raise RuntimeError("Image IDs do not match.")

            logits = model(coarse["image"][None].to(device))
            probability = restore_probability_map(
                logits.float().sigmoid()[0].cpu(),
                coarse["metadata"],
            )

            if not torch.isfinite(probability).all().item():
                raise RuntimeError("Non-finite prediction.")

            for threshold, accumulator in accumulators.items():
                result = accumulator.update(
                    probability, original["mask"]
                )
                per_image.append({
                    "image_id": original["image_id"],
                    "threshold": threshold,
                    **result,
                })

    summary = {
        "checkpoint": str(checkpoint_path),
        "epoch": int(checkpoint["epoch"]),
        "dataset": "ddr",
        "split": "valid",
        "images": count,
        "complete_validation": count == len(coarse_dataset),
        "metrics_sha256": hashlib.sha256(
            metrics_path.read_bytes()
        ).hexdigest(),
        "resolution": "original",
        "threshold_rule": "probability >= threshold",
        "lesion_rule": (
            "8-connected components; any pixel overlap; "
            "maximum-cardinality one-to-one matching"
        ),
        "postprocessing": "none",
        "results": [],
    }

    print("\nOriginal-resolution validation results:")
    for threshold, accumulator in accumulators.items():
        result = accumulator.compute()
        summary["results"].append({
            "threshold": threshold,
            **result,
        })
        print(
            f"Threshold {threshold:.1f}: "
            f"Dice={result['dice']:.4f}, "
            f"lesion sensitivity={result['lesion_sensitivity']:.4f}, "
            f"false positives/image="
            f"{result['false_positives_per_image']:.2f}"
        )

    for name, content in (
        ("summary.json", summary),
        ("per_image.json", per_image),
    ):
        with (output / name).open("w") as handle:
            json.dump(content, handle, indent=2, allow_nan=False)

    print("\nFinished. Results saved to:", output)


if __name__ == "__main__":
    main()