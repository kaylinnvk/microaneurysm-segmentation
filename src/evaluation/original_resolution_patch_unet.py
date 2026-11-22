"""Fair original-resolution evaluation for baseline and paper Patch U-Net checkpoints.

Unlike training-time paper validation, paper predictions are restored to each
source image before metrics are computed against the untouched DDR MA mask.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.inference.patch_inference import reconstruct_probability_map
from src.models.patch_unet import PatchUNet
from src.training.checkpoints import checkpoint_evaluation_settings


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def load_model_and_settings(checkpoint_path: str | Path, device: torch.device):
    """Construct a Patch U-Net and its saved preprocessing/evaluation contract."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise KeyError("Checkpoint must contain model_state_dict and model_config")
    model_config = dict(checkpoint["model_config"])
    model_config["channels"] = tuple(model_config["channels"])
    model = PatchUNet(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint, checkpoint_evaluation_settings(checkpoint)


@torch.inference_mode()
def evaluate_original_resolution(
    model: torch.nn.Module,
    processed_dataset,
    original_dataset,
    *,
    preprocessing: str,
    patch_size: int,
    stride: int,
    threshold: float,
    batch_size: int,
    device: str | torch.device | None = None,
) -> dict:
    """Evaluate all samples against original-resolution MA annotations.

    ``processed_dataset`` is original images for baseline or paper-canvas
    images for paper mode. ``original_dataset`` must contain unmodified source
    masks in the same manifest order. Probabilities—not thresholded masks—are
    restored through paper crop/resize/padding metadata.
    """
    if preprocessing not in {"baseline", "paper"}:
        raise ValueError("preprocessing must be 'baseline' or 'paper'")
    if len(processed_dataset) != len(original_dataset):
        raise ValueError("Processed and original datasets must have equal length")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    accumulator = SegmentationMetricsAccumulator(threshold)
    image_ids, per_image = [], []
    for index in range(len(processed_dataset)):
        processed = processed_dataset[index]
        original = original_dataset[index]
        if processed["image_id"] != original["image_id"]:
            raise ValueError("Processed and original datasets are not aligned")
        probability = reconstruct_probability_map(
            model, processed["image"], patch_size, stride, batch_size, device
        )
        if preprocessing == "paper":
            probability = restore_probability_map(probability, processed["metadata"])
        target = original["mask"]
        if probability.shape != target.shape:
            raise ValueError(
                f"Restored probability and original target disagree for "
                f"{processed['image_id']}: {tuple(probability.shape)} != {tuple(target.shape)}"
            )
        image_ids.append(processed["image_id"])
        per_image.append(accumulator.update(probability, target))
    metrics = accumulator.compute()
    metrics.update({"image_ids": image_ids, "per_image": per_image,
                    "threshold": threshold, "evaluation_space": "original_resolution"})
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True,
                        help="Path for the JSON evaluation report")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    device = _device(args.device)
    model, checkpoint, settings = load_model_and_settings(args.checkpoint, device)
    processed_mode = "paper" if settings["preprocessing"] == "paper" else "original"
    processed = RetinalDataset("ddr", "valid", mode=processed_mode)
    original = RetinalDataset("ddr", "valid", mode="original")
    print(f"Evaluating {len(processed)} DDR-valid images in original coordinates.", flush=True)
    print(f"Checkpoint preprocessing={settings['preprocessing']}; "
          f"patch grid={settings['patch_size']}/{settings['stride']}; "
          f"threshold={settings['threshold']}", flush=True)
    metrics = evaluate_original_resolution(
        model, processed, original, batch_size=args.batch_size, device=device,
        **settings,
    )
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "dataset": "ddr", "split": "valid",
        "evaluated_images": len(metrics["image_ids"]),
        "settings": settings,
        "fov_restricted": False,
        "metrics": metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in (
        "dice", "iou", "precision", "sensitivity", "lesion_sensitivity",
        "false_positives_per_image", "empty_image_false_positives", "empty_images",
        "evaluation_space",
    )}, indent=2))
    print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
