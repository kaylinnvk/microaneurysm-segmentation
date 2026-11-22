"""Compare reference and GPU-accumulating exhaustive DDR-valid inference."""

import argparse
import json
from pathlib import Path

import torch

from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import generate_patch_coordinates
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.inference.patch_inference import reconstruct_probability_map as reference_map
from src.inference.patch_inference_optimized import (
    reconstruct_probability_map as optimized_map,
)
from src.models.patch_unet import PatchUNet
from src.training.checkpoints import checkpoint_preprocessing


@torch.inference_mode()
def compare_implementations(checkpoint_path, threshold=None, batch_size=8, device="auto"):
    target_device = torch.device(
        device if device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    preprocessing = checkpoint_preprocessing(checkpoint)
    patch_size = config.get("patch_size", 256)
    stride = config.get("stride", 128)
    saved_threshold = config.get("threshold", 0.5)
    if threshold is not None and threshold != saved_threshold:
        raise ValueError(
            f"threshold={threshold} disagrees with checkpoint threshold={saved_threshold}; "
            "use the checkpoint setting."
        )
    threshold = saved_threshold
    model_config = checkpoint["model_config"]
    model = PatchUNet(
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        channels=tuple(model_config["channels"]),
        norm_groups=model_config["norm_groups"],
    ).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = RetinalDataset(
        "ddr", "valid", mode="paper" if preprocessing == "paper" else "original"
    )
    reference_metrics = SegmentationMetricsAccumulator(threshold)
    optimized_metrics = SegmentationMetricsAccumulator(threshold)
    max_absolute_difference = 0.0
    total_absolute_difference = 0.0
    probability_count = 0
    threshold_changed_pixels = 0
    total_pixels = 0
    total_patch_count = 0
    per_image = []

    for index in range(len(dataset)):
        sample = dataset[index]
        total_patch_count += len(generate_patch_coordinates(
            tuple(sample["image"].shape[-2:]), patch_size, stride
        ))
        reference = reference_map(
            model, sample["image"], patch_size, stride, batch_size, target_device
        )
        optimized = optimized_map(
            model, sample["image"], patch_size, stride, batch_size, target_device
        )
        delta = (reference - optimized).abs()
        max_delta = float(delta.max())
        max_absolute_difference = max(max_absolute_difference, max_delta)
        total_absolute_difference += float(delta.sum())
        probability_count += delta.numel()
        threshold_changed = int(((reference >= threshold) != (optimized >= threshold)).sum())
        threshold_changed_pixels += threshold_changed
        total_pixels += reference.numel()
        ref_record = reference_metrics.update(reference, sample["mask"])
        opt_record = optimized_metrics.update(optimized, sample["mask"])
        per_image.append({
            "image_id": sample["image_id"],
            "max_abs_probability_difference": max_delta,
            "threshold_changed_pixels": threshold_changed,
            "reference_dice": ref_record["dice"],
            "optimized_dice": opt_record["dice"],
        })

    reference_summary = reference_metrics.compute()
    optimized_summary = optimized_metrics.compute()
    metric_keys = (
        "dice", "iou", "precision", "sensitivity", "lesion_sensitivity",
        "false_positives_per_image", "empty_image_false_positives", "empty_images",
    )
    metric_deltas = {
        key: optimized_summary[key] - reference_summary[key]
        for key in metric_keys
    }
    latest_best = checkpoint.get("best_full_image_dice")
    ref_would_improve = (
        reference_summary["dice"] > latest_best if latest_best is not None else None
    )
    opt_would_improve = (
        optimized_summary["dice"] > latest_best if latest_best is not None else None
    )
    return {
        "epoch": checkpoint.get("epoch"),
        "image_count": len(dataset),
        "total_patch_count": total_patch_count,
        "preprocessing": preprocessing,
        "patch_size": patch_size,
        "stride": stride,
        "patches_per_image": "exhaustive complete grid with edge coverage",
        "threshold": threshold,
        "max_abs_probability_difference": max_absolute_difference,
        "mean_abs_probability_difference": (
            total_absolute_difference / probability_count if probability_count else 0.0
        ),
        "threshold_changed_pixels": threshold_changed_pixels,
        "threshold_changed_fraction": (
            threshold_changed_pixels / total_pixels if total_pixels else 0.0
        ),
        "reference_metrics": reference_summary,
        "optimized_metrics": optimized_summary,
        "optimized_minus_reference_metric_deltas": metric_deltas,
        "reference_would_improve_saved_best": ref_would_improve,
        "optimized_would_improve_saved_best": opt_would_improve,
        "best_checkpoint_decision_differs": (
            ref_would_improve != opt_would_improve
            if ref_would_improve is not None else None
        ),
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Must match checkpoint config; defaults to its saved value.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/patch_unet_validation_equivalence.json")
    args = parser.parse_args()
    report = compare_implementations(
        args.checkpoint, args.threshold, args.batch_size, args.device
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
