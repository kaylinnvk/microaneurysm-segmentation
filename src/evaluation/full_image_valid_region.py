"""Separate DDR evaluation restricted to an estimated retinal field of view."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from matplotlib.figure import Figure

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.evaluation.valid_region_metrics import (
    ValidRegionMetricsAccumulator,
    retinal_evaluation_region,
)
from src.inference.patch_inference_optimized import reconstruct_probability_map
from src.models.patch_unet import PatchUNet

DEFAULT_CHECKPOINT = "outputs/patch_unet_baseline_50ep_optimized_v1/best.pt"
DEFAULT_OUTPUT_DIR = "outputs/patch_unet_valid_region_fov_v1"
PATCH_SIZE = 256
STRIDE = 128
BATCH_SIZE = 8
THRESHOLD = 0.5
EXPECTED_VALID_IMAGES = 149


def _sha256_file(path: Path) -> str:
    """Return a file's SHA256 hex digest using Python 3.10-compatible APIs."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise KeyError("Checkpoint must contain model_state_dict and model_config")
    saved_config = checkpoint.get("config", {})
    expected_settings = {
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "batch_size": BATCH_SIZE,
        "threshold": THRESHOLD,
    }
    for key, expected in expected_settings.items():
        if key in saved_config and saved_config[key] != expected:
            raise ValueError(
                f"Checkpoint {key}={saved_config[key]} does not match {expected}"
            )
    model_config = dict(checkpoint["model_config"])
    model_config["channels"] = tuple(model_config["channels"])
    model = PatchUNet(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def save_fov_overlays(dataset, output_dir: Path, count: int = 6) -> list[dict]:
    """Save deterministic FOV overlays from evenly spaced validation images."""
    if count < 2:
        raise ValueError("count must be at least two")
    if len(dataset) < count:
        raise ValueError(f"Need at least {count} validation images for overlays")
    indexes = [round(i * (len(dataset) - 1) / (count - 1)) for i in range(count)]
    output_dir.mkdir(parents=True, exist_ok=False)
    saved = []
    for display_index, dataset_index in enumerate(indexes, start=1):
        sample = dataset[dataset_index]
        image = sample["image"].detach().cpu()
        _, effective_fov = retinal_evaluation_region(image, sample["valid_mask"])
        rgb = image.permute(1, 2, 0).numpy()
        overlay = rgb.copy()
        outside = ~effective_fov.numpy()
        overlay[outside] = overlay[outside] * 0.45 + [0.55, 0, 0]
        fig = Figure(figsize=(12, 6))
        axes = fig.subplots(1, 2)
        axes[0].imshow(rgb)
        axes[0].set_title(f"Original: {sample['image_id']}")
        axes[1].imshow(overlay)
        if effective_fov.any() and not effective_fov.all():
            axes[1].contour(
                effective_fov.numpy(), levels=[0.5], colors=["lime"], linewidths=0.5
            )
        axes[1].set_title("Estimated FOV: green boundary; excluded pixels: red")
        for ax in axes:
            ax.axis("off")
        path = output_dir / f"{display_index:02d}_index_{dataset_index:03d}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        fig.clear()
        saved.append(
            {
                "image_id": sample["image_id"],
                "dataset_index": dataset_index,
                "path": str(path),
                "fov_coverage": float(effective_fov.float().mean()),
            }
        )
    return saved


@torch.inference_mode()
def evaluate_full_images_with_fov(model, dataset, device="cuda") -> dict:
    """Compute baseline and FOV metrics from one map reconstruction per image."""
    original = SegmentationMetricsAccumulator(THRESHOLD)
    restricted = ValidRegionMetricsAccumulator(THRESHOLD)
    original_per_image = []
    restricted_per_image = []
    image_ids = []
    fov_pixels = full_pixels = 0

    for index in range(len(dataset)):
        sample = dataset[index]
        if sample.get("metadata", {}).get("spatially_augmented", False):
            raise ValueError("FOV evaluation requires unaugmented original RGB images")
        image = sample["image"]
        target = sample["mask"]
        valid_mask = sample["valid_mask"]
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("image must have shape [3,H,W]")
        fov_mask, region = retinal_evaluation_region(image, valid_mask)
        fov_pixels += int(fov_mask.sum())
        full_pixels += fov_mask.numel()

        probability = reconstruct_probability_map(
            model, image, PATCH_SIZE, STRIDE, BATCH_SIZE, device
        )
        original_per_image.append(original.update(probability, target))
        restricted_row = restricted.update(probability, target, region)
        restricted_row.update(
            {
                "image_id": sample["image_id"],
                "estimated_fov_coverage": float(fov_mask.float().mean()),
            }
        )
        restricted_per_image.append(restricted_row)
        image_ids.append(sample["image_id"])

    original_summary = original.compute()
    original_summary.update(
        {
            "image_count": len(image_ids),
            "threshold": THRESHOLD,
        }
    )
    restricted_summary = restricted.compute()
    restricted_summary["estimated_fov_coverage"] = (
        fov_pixels / full_pixels if full_pixels else None
    )
    restricted_summary["threshold"] = THRESHOLD
    restricted_summary["per_image"] = restricted_per_image
    return {
        "image_ids": image_ids,
        "original": original_summary,
        "fov_restricted": restricted_summary,
        "original_per_image": original_per_image,
        "region_definition": {
            "description": "max(R,G,B) > 13 on reconstructed uint8 RGB pixels",
            "comparison": "strictly greater than 13",
            "combined_with": "RetinalDataset valid_mask (letterbox validity)",
            "lesion_boundary_policy": (
                "mask prediction and annotation first, then recompute 8-connected "
                "components and one-to-one overlap matching"
            ),
        },
        "inference": {
            "patch_size": PATCH_SIZE,
            "stride": STRIDE,
            "batch_size": BATCH_SIZE,
            "threshold": THRESHOLD,
            "reconstructions_per_image": 1,
            "backend": "src.inference.patch_inference_optimized.reconstruct_probability_map",
            "amp": False,
        },
    }


def _json_default(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--overlays-only",
        action="store_true",
        help="Save six FOV overlays without loading a checkpoint or running inference",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not args.overlays_only and not checkpoint_path.is_file():
        parser.error(f"checkpoint not found: {checkpoint_path}")
    if output_dir.exists():
        parser.error(
            f"output directory already exists; refusing to overwrite: {output_dir}"
        )

    device = torch.device(args.device)
    if (
        not args.overlays_only
        and device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        parser.error("CUDA was requested but is unavailable")
    dataset = RetinalDataset("ddr", "valid", mode="original")
    if len(dataset) != EXPECTED_VALID_IMAGES:
        parser.error(
            f"expected {EXPECTED_VALID_IMAGES} DDR validation images, found {len(dataset)}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    overlays = save_fov_overlays(dataset, output_dir / "fov_overlays", count=6)
    (output_dir / "overlay_manifest.json").write_text(
        json.dumps(overlays, indent=2), encoding="utf-8"
    )
    if args.overlays_only:
        print(
            f"Six FOV overlays saved to {output_dir / 'fov_overlays'}; no inference performed."
        )
        return
    model, checkpoint = load_model(checkpoint_path, device)
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    report = evaluate_full_images_with_fov(model, dataset, device)
    manifest_path = dataset.root / "data" / "splits" / "ddr" / "valid.csv"
    manifest_sha256 = _sha256_file(manifest_path)
    report["experiment"] = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": checkpoint_sha256,
        "dataset": "ddr",
        "split": "valid",
        "mode": "original",
        "validation_manifest_sha256": manifest_sha256,
        "model_config": checkpoint["model_config"],
        "torch_version": torch.__version__,
        "device": str(device),
        "overlay_samples": overlays,
        "fov_heuristic_is_anatomical_ground_truth": False,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "overlay_paths": [entry["path"] for entry in overlays],
                "original": report["original"],
                "fov_restricted": {
                    key: value
                    for key, value in report["fov_restricted"].items()
                    if key != "per_image"
                },
            },
            indent=2,
            default=_json_default,
        )
    )


if __name__ == "__main__":
    main()
