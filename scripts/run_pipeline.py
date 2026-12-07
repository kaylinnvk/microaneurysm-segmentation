"""Run baseline two-stage microaneurysm segmentation inference.

Only Patch U-Net checkpoints trained with the original-resolution ``baseline``
preprocessing contract are supported. Paper-preprocessed patch checkpoints use
a different coordinate space and are deliberately rejected rather than mixed
with the original-image coordinates used by ``src.pipeline.run_pipeline``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from src.numpy_checkpoint_compat import ensure_numpy_checkpoint_compat

from src.data_processing.datasets import RetinalDataset
from src.evaluation.integrated import IntegratedMetricsAccumulator, finite_seconds
from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet
from src.pipeline import run_pipeline
from src.selection.strategies import (
    select_probability,
    select_random,
    select_uncertainty,
)
from src.training.checkpoints import checkpoint_evaluation_settings

ROOT = Path(__file__).resolve().parents[1]
SELECTORS = {
    "probability": select_probability,
    "uncertainty": select_uncertainty,
    "random": select_random,
}
RANDOM_SEED_DERIVATION = "sha256(experiment_seed + '\\0' + image_id), first 8 bytes big-endian"


class RunFailedError(RuntimeError):
    """Expose a created run directory when a later write or inference step fails."""

    def __init__(self, output_dir: Path, cause: Exception):
        super().__init__(str(cause))
        self.output_dir = output_dir
        self.cause = cause


def _read_checkpoint(path: str | Path, label: str) -> tuple[Path, dict]:
    """Load a trusted local checkpoint after validating its filesystem path."""
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{label} checkpoint not found: {checkpoint_path}")
    ensure_numpy_checkpoint_compat()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"{label} checkpoint must contain a dictionary payload")
    return checkpoint_path, checkpoint


def load_coarse_model(
    path: str | Path, device: torch.device,
) -> tuple[CoarseUNet, dict, Path]:
    """Construct the coarse model from its training checkpoint."""
    checkpoint_path, checkpoint = _read_checkpoint(path, "Coarse U-Net")
    try:
        settings = checkpoint["settings"]
        model_config = settings["model"]
        image_size = settings["image_size"]
        state_dict = checkpoint["model"]
    except KeyError as exc:
        raise ValueError(
            "Coarse U-Net checkpoint is missing the expected training fields "
            "('settings.model', 'settings.image_size', or 'model')"
        ) from exc
    if not isinstance(model_config, dict):
        raise TypeError("Coarse U-Net checkpoint model configuration must be a dictionary")
    if (not isinstance(image_size, (list, tuple)) or len(image_size) != 2
            or any(not isinstance(value, int) or value <= 0 for value in image_size)):
        raise ValueError("Coarse U-Net checkpoint image_size must contain two positive integers")
    try:
        model = CoarseUNet(**model_config)
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Coarse U-Net checkpoint architecture is incompatible: {checkpoint_path}"
        ) from exc
    model.to(device).eval()
    return model, checkpoint, checkpoint_path


def load_patch_model(
    path: str | Path, device: torch.device,
) -> tuple[PatchUNet, dict, dict, Path]:
    """Construct a baseline Patch U-Net and expose its saved input contract."""
    checkpoint_path, checkpoint = _read_checkpoint(path, "Patch U-Net")
    try:
        model_config = dict(checkpoint["model_config"])
        state_dict = checkpoint["model_state_dict"]
        settings = checkpoint_evaluation_settings(checkpoint)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Patch U-Net checkpoint has an invalid configuration: {checkpoint_path}"
        ) from exc
    if settings["preprocessing"] != "baseline":
        raise ValueError(
            "This integration runner supports only baseline Patch U-Net "
            "preprocessing because it crops original-resolution images; "
            f"checkpoint uses {settings['preprocessing']!r}."
        )
    if "channels" in model_config:
        model_config["channels"] = tuple(model_config["channels"])
    try:
        model = PatchUNet(**model_config)
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Patch U-Net checkpoint architecture is incompatible: {checkpoint_path}"
        ) from exc
    model.to(device).eval()
    return model, checkpoint, settings, checkpoint_path


def resolve_pipeline_settings(
    checkpoint_settings: dict,
    patch_size: int | None,
    stride: int | None,
    threshold: float | None,
) -> tuple[int, int, float]:
    """Use saved Patch U-Net geometry unless an identical override is supplied."""
    saved_patch_size = checkpoint_settings["patch_size"]
    saved_stride = checkpoint_settings["stride"]
    resolved_patch_size = saved_patch_size if patch_size is None else patch_size
    resolved_stride = saved_stride if stride is None else stride
    if resolved_patch_size != saved_patch_size or resolved_stride != saved_stride:
        raise ValueError(
            "Patch size and stride must match the Patch U-Net checkpoint "
            f"({saved_patch_size}/{saved_stride}); got "
            f"{resolved_patch_size}/{resolved_stride}"
        )
    if threshold is None:
        threshold = checkpoint_settings["threshold"]
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    return resolved_patch_size, resolved_stride, float(threshold)


def pair_samples(
    coarse_dataset: Sequence[dict], original_dataset: Sequence[dict],
) -> list[tuple[dict, dict]]:
    """Pair datasets by image ID and reject missing or duplicate IDs."""
    def index(dataset: Sequence[dict], label: str) -> dict[str, dict]:
        result = {}
        for sample in dataset:
            image_id = sample.get("image_id")
            if not isinstance(image_id, str) or not image_id:
                raise ValueError(f"{label} dataset has a missing image_id")
            if image_id in result:
                raise ValueError(f"{label} dataset has duplicate image_id: {image_id}")
            result[image_id] = sample
        return result

    coarse_by_id = index(coarse_dataset, "Coarse")
    original_by_id = index(original_dataset, "Original")
    if coarse_by_id.keys() != original_by_id.keys():
        missing_original = sorted(coarse_by_id.keys() - original_by_id.keys())
        missing_coarse = sorted(original_by_id.keys() - coarse_by_id.keys())
        raise ValueError(
            "Coarse/original dataset image IDs differ; "
            f"missing original={missing_original[:3]}, missing coarse={missing_coarse[:3]}"
        )
    return [(sample, original_by_id[image_id]) for image_id, sample in coarse_by_id.items()]


def _validate_sample_pair(coarse_sample: dict, original_sample: dict) -> None:
    """Validate geometry before model execution produces an opaque tensor error."""
    if coarse_sample["image_id"] != original_sample["image_id"]:
        raise ValueError("Coarse and original samples must have matching image IDs")
    original_image = original_sample["image"]
    original_mask = original_sample["mask"]
    if original_image.ndim != 3 or original_image.shape[0] != 3:
        raise ValueError("Original image must have shape [3,H,W]")
    if original_mask.shape != (1, *original_image.shape[-2:]):
        raise ValueError("Original image and mask dimensions do not match")
    metadata = coarse_sample["metadata"]
    if tuple(metadata.get("original_size", ())) != tuple(original_image.shape[-2:]):
        raise ValueError("Coarse metadata original_size does not match original image geometry")


def _create_output_directory(output_root: str | Path) -> Path:
    root = Path(output_root).expanduser()
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f"pipeline_{datetime.now():%Y%m%d_%H%M%S_%f}"
    for index in range(1000):
        candidate = root / (stem if index == 0 else f"{stem}_{index}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("Could not create a unique pipeline output directory")


def derive_image_seed(experiment_seed: int, image_id: str) -> int:
    """Return a process-stable random-selection seed for one image."""
    if isinstance(experiment_seed, bool) or not isinstance(experiment_seed, int):
        raise TypeError("experiment_seed must be an integer")
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("image_id must be a non-empty string")
    payload = f"{experiment_seed}\0{image_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _selector(name: str, seed: int, image_id: str | None = None):
    if name not in SELECTORS:
        raise ValueError(f"Unknown selection strategy: {name}")
    if name != "random":
        return SELECTORS[name]
    if image_id is None:
        return partial(select_random, seed=seed)
    return partial(select_random, seed=derive_image_seed(seed, image_id))


def _synchronize(device: torch.device) -> None:
    """Synchronize only CUDA work so CPU timing remains inexpensive."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_pipeline(device: torch.device, callback):
    """Measure pipeline work, excluding later metrics and artifact serialization."""
    _synchronize(device)
    started = time.perf_counter()
    result = callback()
    _synchronize(device)
    return result, finite_seconds(time.perf_counter() - started)


def _atomic_json_write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _write_run_status(path: Path, status: str, configuration: dict, error: Exception | None = None) -> None:
    payload = {"status": status, "configuration": configuration}
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error_message"] = str(error)
    _atomic_json_write(path, payload)


def run_inference(
    coarse_model: torch.nn.Module,
    patch_model: torch.nn.Module,
    coarse_dataset: Sequence[dict],
    original_dataset: Sequence[dict],
    *,
    selection_strategy: str,
    budget: int,
    patch_size: int,
    stride: int,
    threshold: float,
    seed: int,
    output_root: str | Path,
    max_images: int | None = None,
    provenance: dict | None = None,
    save_predictions: bool = True,
) -> Path:
    """Run, evaluate, and optionally save paired original-resolution predictions."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a non-negative integer")
    if patch_size <= 0 or stride <= 0 or stride > patch_size:
        raise ValueError("stride must be between 1 and patch_size")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if max_images is not None and max_images <= 0:
        raise ValueError("max_images must be positive when provided")
    coarse_device = next(coarse_model.parameters()).device
    patch_device = next(patch_model.parameters()).device
    if coarse_device != patch_device:
        raise ValueError(
            "Coarse and patch models must be on the same device; "
            f"got coarse={coarse_device} and patch={patch_device}"
        )

    pairs = pair_samples(coarse_dataset, original_dataset)
    if max_images is not None:
        pairs = pairs[:max_images]
    for coarse_sample, original_sample in pairs:
        _validate_sample_pair(coarse_sample, original_sample)

    output_dir = _create_output_directory(output_root)
    run_configuration = {
        "selection_strategy": selection_strategy, "seed": seed, "budget": budget,
        "patch_size": patch_size, "stride": stride, "threshold": threshold,
        "device": str(coarse_device), "save_predictions": save_predictions,
        "provenance": provenance or {},
    }
    status_path = output_dir / "status.json"
    _write_run_status(status_path, "running", run_configuration)
    metrics = IntegratedMetricsAccumulator(threshold)

    records = []
    inference_seconds = evaluation_seconds = disk_write_seconds = 0.0
    try:
        for index, (coarse_sample, original_sample) in enumerate(pairs):
            image_seed = derive_image_seed(seed, original_sample["image_id"])
            selector = _selector(selection_strategy, seed, original_sample["image_id"])
            result, elapsed_seconds = _timed_pipeline(
                coarse_device,
                lambda coarse_sample=coarse_sample, original_sample=original_sample, selector=selector: run_pipeline(
                    coarse_model, patch_model, coarse_sample, original_sample,
                    budget=budget, patch_size=patch_size, stride=stride,
                    selector=selector,
                ),
            )
            inference_seconds += elapsed_seconds
            final_probs = result["final_probs"].detach().cpu()
            coarse_probs = result["coarse_probs"].detach().cpu()
            evaluation_started = time.perf_counter()
            image_metrics = metrics.update(coarse_probs, final_probs, original_sample["mask"])
            image_evaluation_seconds = finite_seconds(time.perf_counter() - evaluation_started)
            evaluation_seconds += image_evaluation_seconds
            prediction_path = None
            image_disk_write_seconds = 0.0
            if save_predictions:
                write_started = time.perf_counter()
                prediction_path = output_dir / f"prediction_{index:04d}.pt"
                torch.save({
                    "image_id": original_sample["image_id"],
                    "coarse_probs": coarse_probs,
                    "final_probs": final_probs,
                    "final_mask": final_probs >= threshold,
                    "selected_coordinates": result["selected_coordinates"],
                    "candidate_count": result["candidate_count"],
                    "threshold": threshold,
                }, prediction_path)
                image_disk_write_seconds = finite_seconds(time.perf_counter() - write_started)
                disk_write_seconds += image_disk_write_seconds
            records.append({
                "image_id": original_sample["image_id"],
                "prediction_file": prediction_path.name if prediction_path else None,
                "original_shape": list(final_probs.shape),
                "selected_coordinates": [list(coord) for coord in result["selected_coordinates"]],
                "candidate_count": result["candidate_count"],
                "selected_count": len(result["selected_coordinates"]),
                "effective_random_seed": image_seed if selection_strategy == "random" else None,
                "inference_seconds": elapsed_seconds,
                "evaluation_seconds": image_evaluation_seconds,
                "disk_write_seconds": image_disk_write_seconds,
                "coarse_metrics": image_metrics["coarse"],
                "refined_metrics": image_metrics["refined"],
            })

        report = {
            "selection_strategy": selection_strategy,
            "seed": seed,
            "budget": budget,
            "patch_size": patch_size,
            "stride": stride,
            "threshold": threshold,
            "device": str(coarse_device),
            "save_predictions": save_predictions,
            "random_seed_derivation": RANDOM_SEED_DERIVATION,
            "images": records,
            "provenance": provenance or {},
        }
        _atomic_json_write(output_dir / "run.json", report)
        aggregate_metrics = metrics.compute()
        metrics_report = {
            "threshold": threshold,
            "images_evaluated": len(records),
            "metric_definition": {
                "dice": "pooled original-resolution pixel Dice at probability >= threshold",
                "lesion_sensitivity": (
                    "8-connected ground-truth lesions matched one-to-one to "
                    "8-connected predictions by any-pixel overlap"
                ),
                "false_positives_per_image": (
                    "unmatched predicted components divided by evaluated images"
                ),
                "aggregation": "existing SegmentationMetricsAccumulator",
            },
            **aggregate_metrics,
            "timing_seconds": {
                "pipeline_inference_total": inference_seconds,
                "pipeline_inference_mean_per_image": (
                    inference_seconds / len(records) if records else 0.0
                ),
                "metric_evaluation_total": evaluation_seconds,
                "prediction_disk_writing_total": disk_write_seconds,
            },
        }
        _atomic_json_write(output_dir / "metrics.json", metrics_report)
        _write_per_image_metrics(output_dir / "per_image_metrics.csv", records)
        _write_run_status(status_path, "complete", run_configuration)
    except Exception as exc:
        _write_run_status(status_path, "failed", run_configuration, exc)
        raise RunFailedError(output_dir, exc) from exc
    return output_dir


def _write_per_image_metrics(path: Path, records: list[dict]) -> None:
    """Serialize per-image metrics without introducing a competing metric API."""
    metric_names = (
        "dice", "iou", "precision", "sensitivity", "lesion_sensitivity",
        "false_positives_per_image", "empty_image_false_positives", "empty_images",
    )
    fieldnames = [
        "image_id", "prediction_file", "original_shape", "candidate_count",
        "selected_count", "selected_coordinates", "inference_seconds",
        "evaluation_seconds", "disk_write_seconds",
        *[f"coarse_{name}" for name in metric_names],
        *[f"refined_{name}" for name in metric_names],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {
                "image_id": record["image_id"],
                "prediction_file": record["prediction_file"],
                "original_shape": json.dumps(record["original_shape"]),
                "candidate_count": record["candidate_count"],
                "selected_count": record["selected_count"],
                "selected_coordinates": json.dumps(record["selected_coordinates"]),
                "inference_seconds": record["inference_seconds"],
                "evaluation_seconds": record["evaluation_seconds"],
                "disk_write_seconds": record["disk_write_seconds"],
            }
            row.update({
                f"coarse_{name}": record["coarse_metrics"][name]
                for name in metric_names
            })
            row.update({
                f"refined_{name}": record["refined_metrics"][name]
                for name in metric_names
            })
            writer.writerow(row)


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-checkpoint", required=True)
    parser.add_argument("--patch-checkpoint", required=True)
    parser.add_argument("--dataset", choices=("ddr", "idrid"), default="ddr")
    parser.add_argument("--dataset-root", default=str(ROOT))
    parser.add_argument("--split", default="valid")
    parser.add_argument("--selection-strategy", choices=tuple(SELECTORS), default="probability")
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/pipeline")
    parser.add_argument("--max-images", type=int)
    parser.add_argument(
        "--no-save-predictions", action="store_true",
        help="Save metrics and metadata without per-image probability tensors.",
    )
    args = parser.parse_args()

    if args.budget < 0:
        parser.error("--budget must be non-negative")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    device = _device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)

    coarse_model, coarse_checkpoint, coarse_path = load_coarse_model(
        args.coarse_checkpoint, device
    )
    patch_model, patch_checkpoint, patch_settings, patch_path = load_patch_model(
        args.patch_checkpoint, device
    )
    patch_size, stride, threshold = resolve_pipeline_settings(
        patch_settings, args.patch_size, args.stride, args.threshold
    )
    root = Path(args.dataset_root).expanduser().resolve()
    coarse_dataset = RetinalDataset(
        args.dataset, args.split, mode="coarse",
        image_size=tuple(coarse_checkpoint["settings"]["image_size"]), root=root,
    )
    original_dataset = RetinalDataset(
        args.dataset, args.split, mode="original", root=root,
    )
    output_dir = run_inference(
        coarse_model, patch_model, coarse_dataset, original_dataset,
        selection_strategy=args.selection_strategy, budget=args.budget,
        patch_size=patch_size, stride=stride, threshold=threshold,
        seed=args.seed, output_root=args.output_dir, max_images=args.max_images,
        provenance={
            "coarse_checkpoint": str(coarse_path),
            "coarse_epoch": coarse_checkpoint.get("epoch"),
            "patch_checkpoint": str(patch_path),
            "patch_epoch": patch_checkpoint.get("epoch"),
            "patch_preprocessing": patch_settings["preprocessing"],
            "dataset": args.dataset,
            "split": args.split,
            "dataset_root": str(root),
        },
        save_predictions=not args.no_save_predictions,
    )
    print(f"Saved {len(json.loads((output_dir / 'run.json').read_text())['images'])} predictions to {output_dir}")


if __name__ == "__main__":
    main()
