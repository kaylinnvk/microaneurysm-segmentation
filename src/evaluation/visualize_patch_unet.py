#!/usr/bin/env python3
"""Create diagnostic visualizations for the trained DDR Patch U-Net.

Run from the repository root:
    python -m src.evaluation.visualize_patch_unet

This script is read-only with respect to model checkpoints and dataset files.
It uses the same exhaustive patch reconstruction and metric accumulator as
full_image_optimized.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.inference.patch_inference_optimized import reconstruct_probability_map
from src.models.patch_unet import PatchUNet
from src.training.checkpoints import checkpoint_preprocessing


DEFAULT_CHECKPOINT = (
    "outputs/patch_unet_baseline_50ep_optimized_v1/best.pt"
)
DEFAULT_OUTPUT = (
    "outputs/patch_unet_baseline_50ep_optimized_v1/visualizations"
)


def install_numpy_pickle_compatibility() -> None:
    """Allow NumPy-1.x environments to unpickle checkpoints saved with NumPy 2."""
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = np.core
    if "numpy._core.multiarray" not in sys.modules:
        sys.modules["numpy._core.multiarray"] = np.core.multiarray
    multiarray_umath = getattr(np.core, "_multiarray_umath", None)
    if multiarray_umath is not None:
        sys.modules.setdefault(
            "numpy._core._multiarray_umath", multiarray_umath
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize exhaustive DDR validation predictions from Patch U-Net."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--patch-size", type=int, default=None,
                        help="Must match checkpoint config; defaults to its saved value.")
    parser.add_argument("--stride", type=int, default=None,
                        help="Must match checkpoint config; defaults to its saved value.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Must match checkpoint config; defaults to its saved value.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional smoke-test limit. Omit to process all 149 validation images.",
    )
    parser.add_argument("--dpi", type=int, default=120)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[PatchUNet, dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    install_numpy_pickle_compatibility()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if "model_state_dict" not in checkpoint or "model_config" not in checkpoint:
        raise KeyError(
            "Checkpoint must contain model_state_dict and model_config."
        )

    model_config = dict(checkpoint["model_config"])
    if "channels" in model_config:
        model_config["channels"] = tuple(model_config["channels"])

    model = PatchUNet(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def checkpoint_evaluation_settings(
    checkpoint: dict, args: argparse.Namespace
) -> tuple[str, int, int, float]:
    """Resolve and validate the preprocessing and geometry saved in a checkpoint."""
    config = checkpoint.get("config") or {}
    preprocessing = checkpoint_preprocessing(checkpoint)
    defaults = {"patch_size": 256, "stride": 128, "threshold": 0.5}
    resolved = {}
    for key, fallback in defaults.items():
        saved = config.get(key, fallback)
        requested = getattr(args, key)
        if requested is not None and requested != saved:
            raise ValueError(
                f"--{key.replace('_', '-')}={requested} disagrees with "
                f"checkpoint {key}={saved}; use the checkpoint setting."
            )
        resolved[key] = saved
    if resolved["patch_size"] <= 0 or resolved["stride"] <= 0:
        raise ValueError("Checkpoint patch size and stride must be positive.")
    if not 0.0 <= resolved["threshold"] <= 1.0:
        raise ValueError("Checkpoint threshold must be between 0 and 1.")
    return preprocessing, resolved["patch_size"], resolved["stride"], resolved["threshold"]


def safe_name(value: Any, index: int) -> str:
    name = str(value)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    if not name:
        name = f"image_{index:03d}"
    return f"{index:03d}_{name}"


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def overlay_errors(
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    overlay = rgb.copy()
    alpha = 0.62
    colors = {
        "tp": np.array([0.05, 0.85, 0.20], dtype=np.float32),
        "fp": np.array([0.95, 0.10, 0.10], dtype=np.float32),
        "fn": np.array([0.10, 0.35, 1.00], dtype=np.float32),
    }
    for mask, color in ((tp, colors["tp"]), (fp, colors["fp"]), (fn, colors["fn"])):
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color

    return overlay.clip(0.0, 1.0), tp, fp, fn


def save_diagnostic_panel(
    path: Path,
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    metric_row: dict,
    dpi: int,
) -> None:
    overlay, _, _, _ = overlay_errors(rgb, gt, pred)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    panels = [
        (axes[0, 0], rgb, "Original fundus image", None),
        (axes[0, 1], gt, "Ground-truth mask", "gray"),
        (axes[1, 0], pred, "Predicted mask (thresholded)", "gray"),
        (axes[1, 1], overlay, "Prediction errors overlaid on image", None),
    ]

    for ax, image, title, cmap in panels:
        if cmap is None:
            ax.imshow(image)
        else:
            ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    legend = [
        Patch(facecolor="#0DD933", label="True positive"),
        Patch(facecolor="#F21A1A", label="False positive"),
        Patch(facecolor="#1A59FF", label="False negative"),
    ]
    axes[1, 1].legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    dice = as_float(metric_row.get("dice"))
    sensitivity = as_float(metric_row.get("sensitivity"))
    lesion_sensitivity = as_float(metric_row.get("lesion_sensitivity"))
    title = (
        f"{metric_row['image_id']} | "
        f"Dice {dice:.4f} | Sensitivity {sensitivity:.4f} | "
        f"Lesion sensitivity {lesion_sensitivity:.4f}"
    )
    fig.suptitle(title, fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_probability_heatmap(
    path: Path,
    probability: np.ndarray,
    image_id: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(probability, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_title(f"Patch U-Net probability map: {image_id}")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Probability")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def copy_selected(
    rows: list[dict],
    destination: Path,
    num_examples: int,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for row in rows[:num_examples]:
        source = Path(row["panel_path"])
        if source.is_file():
            shutil.copy2(source, destination / source.name)


def write_summary_csv(rows: list[dict], path: Path) -> None:
    preferred = [
        "index", "image_id", "dice", "iou", "precision", "sensitivity",
        "lesion_sensitivity", "false_positives_per_image",
        "empty_image_false_positives", "empty_images",
        "gt_pixels", "predicted_pixels", "tp_pixels", "fp_pixels",
        "fn_pixels", "valid_pixel_fraction",
    ]
    all_keys = set().union(*(row.keys() for row in rows)) if rows else set()
    fields = [key for key in preferred if key in all_keys]
    fields.extend(sorted(all_keys - set(fields) - {"panel_path", "probability_path"}))

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(json_safe(row[key]))
                if isinstance(row.get(key), (dict, list, tuple))
                else json_safe(row.get(key))
                for key in fields
            })


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    print(f"Device: {device}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Output: {output_dir}", flush=True)

    model, checkpoint = load_model(checkpoint_path, device)
    preprocessing, patch_size, stride, threshold = checkpoint_evaluation_settings(
        checkpoint, args
    )
    print(
        f"Loaded checkpoint epoch {checkpoint.get('epoch', 'unknown')} "
        f"with model config {model.config}",
        flush=True,
    )

    # Match the checkpoint's PatchDataset input coordinate system exactly.
    dataset_mode = "paper" if preprocessing == "paper" else "original"
    dataset = RetinalDataset("ddr", "valid", mode=dataset_mode)
    total_images = len(dataset)
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError("--max-images must be positive.")
        image_count = min(total_images, args.max_images)
    else:
        image_count = total_images

    if total_images != 149:
        print(
            f"WARNING: expected 149 DDR valid images, found {total_images}.",
            flush=True,
        )
    print(
        f"Validation images: {image_count}/{total_images}; "
        f"preprocessing: {preprocessing}; patch grid: {patch_size}/{stride}; "
        f"threshold: {threshold}",
        flush=True,
    )

    all_dir = output_dir / "all_predictions"
    probability_dir = output_dir / "probability_maps"
    best_dir = output_dir / "best_predictions"
    worst_dir = output_dir / "worst_predictions"
    empty_dir = output_dir / "empty_images"
    fp_dir = output_dir / "error_analysis" / "false_positives"
    fn_dir = output_dir / "error_analysis" / "false_negatives"

    for directory in (
        all_dir, probability_dir, best_dir, worst_dir, empty_dir, fp_dir, fn_dir
    ):
        directory.mkdir(parents=True, exist_ok=True)

    accumulator = SegmentationMetricsAccumulator(threshold)
    rows: list[dict] = []

    for index in range(image_count):
        sample = dataset[index]
        image_id = str(sample["image_id"])
        stem = safe_name(image_id, index)

        image_tensor = sample["image"]
        mask_tensor = sample["mask"]
        valid_tensor = sample.get("valid_mask")

        # Same optimized exhaustive patch inference used by full-image validation.
        probability_tensor = reconstruct_probability_map(
            model=model,
            image=image_tensor,
            patch_size=patch_size,
            stride=stride,
            batch_size=args.batch_size,
            device=device,
        )

        # Match full_image_optimized.evaluate_full_images exactly: the metric
        # accumulator receives probability and mask, not valid_mask.
        per_image_metrics = accumulator.update(probability_tensor, mask_tensor)

        rgb = (
            image_tensor.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
        ).clip(0.0, 1.0)
        gt = mask_tensor.detach().cpu().squeeze(0).numpy() > 0.5
        probability = (
            probability_tensor.detach().cpu().squeeze(0).numpy().astype(np.float32)
        )
        pred = probability >= threshold

        tp_pixels = int(np.logical_and(pred, gt).sum())
        fp_pixels = int(np.logical_and(pred, ~gt).sum())
        fn_pixels = int(np.logical_and(~pred, gt).sum())
        gt_pixels = int(gt.sum())
        predicted_pixels = int(pred.sum())

        metric_row = dict(per_image_metrics or {})
        metric_row.update({
            "index": index,
            "image_id": image_id,
            "gt_pixels": gt_pixels,
            "predicted_pixels": predicted_pixels,
            "tp_pixels": tp_pixels,
            "fp_pixels": fp_pixels,
            "fn_pixels": fn_pixels,
            "valid_pixel_fraction": (
                float((valid_tensor.detach().cpu().numpy() > 0.5).mean())
                if valid_tensor is not None else float("nan")
            ),
        })

        # Fallback only if a per-image metric is not exposed by the accumulator.
        if metric_row.get("dice") is None:
            denominator = 2 * tp_pixels + fp_pixels + fn_pixels
            metric_row["dice"] = (
                2 * tp_pixels / denominator if denominator else 1.0
            )
        if metric_row.get("iou") is None:
            denominator = tp_pixels + fp_pixels + fn_pixels
            metric_row["iou"] = (
                tp_pixels / denominator if denominator else 1.0
            )

        panel_path = all_dir / f"{stem}.png"
        probability_path = probability_dir / f"{stem}_probability.png"
        save_diagnostic_panel(
            panel_path, rgb, gt, pred, metric_row, args.dpi
        )
        save_probability_heatmap(
            probability_path, probability, image_id, args.dpi
        )

        metric_row["panel_path"] = str(panel_path)
        metric_row["probability_path"] = str(probability_path)
        rows.append(metric_row)

        print(
            f"[{index + 1:03d}/{image_count:03d}] {image_id} | "
            f"Dice={as_float(metric_row.get('dice')):.4f} | "
            f"GT={gt_pixels} | Pred={predicted_pixels} | "
            f"FP={fp_pixels} | FN={fn_pixels}",
            flush=True,
        )

    aggregate_metrics = accumulator.compute()
    aggregate_path = output_dir / "aggregate_metrics.json"
    aggregate_path.write_text(
        json.dumps(json_safe(aggregate_metrics), indent=2),
        encoding="utf-8",
    )

    summary_path = output_dir / "summary.csv"
    write_summary_csv(rows, summary_path)

    positive_gt_rows = [row for row in rows if row["gt_pixels"] > 0]
    empty_gt_rows = [row for row in rows if row["gt_pixels"] == 0]

    best_rows = sorted(
        positive_gt_rows,
        key=lambda row: as_float(row.get("dice"), -1.0),
        reverse=True,
    )
    worst_rows = sorted(
        positive_gt_rows,
        key=lambda row: (
            as_float(row.get("dice"), 2.0),
            -int(row["fp_pixels"]),
        ),
    )
    fp_rows = sorted(rows, key=lambda row: int(row["fp_pixels"]), reverse=True)
    fn_rows = sorted(rows, key=lambda row: int(row["fn_pixels"]), reverse=True)

    copy_selected(best_rows, best_dir, args.num_examples)
    copy_selected(worst_rows, worst_dir, args.num_examples)

    # Keep all empty-ground-truth cases; they are important for measuring
    # false-positive behavior on images without annotated lesions.
    copy_selected(empty_gt_rows, empty_dir, len(empty_gt_rows))
    copy_selected([r for r in fp_rows if r["fp_pixels"] > 0], fp_dir, args.num_examples)
    copy_selected([r for r in fn_rows if r["fn_pixels"] > 0], fn_dir, args.num_examples)

    run_config = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "dataset": "ddr",
        "split": "valid",
        "preprocessing": preprocessing,
        "mode": dataset_mode,
        "images_processed": image_count,
        "dataset_images": total_images,
        "patch_size": patch_size,
        "stride": stride,
        "batch_size": args.batch_size,
        "threshold": threshold,
        "device": str(device),
        "metrics_match": (
            "SegmentationMetricsAccumulator.update(probability, mask), "
            "matching full_image_optimized.py; valid_mask is reported but "
            "not applied to metrics"
        ),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(json_safe(run_config), indent=2),
        encoding="utf-8",
    )

    print("\nVisualization complete.", flush=True)
    print(f"Processed images: {image_count}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print(f"Aggregate metrics: {aggregate_path}", flush=True)
    print(f"All diagnostic panels: {all_dir}", flush=True)
    print(f"Probability maps: {probability_dir}", flush=True)
    print(f"Best/worst examples: {best_dir} / {worst_dir}", flush=True)
    print(f"Empty images: {empty_dir}", flush=True)
    print(f"Error analysis: {fp_dir} / {fn_dir}", flush=True)


def main() -> None:
    args = parse_args()
    if ((args.patch_size is not None and args.patch_size <= 0)
            or (args.stride is not None and args.stride <= 0)
            or args.batch_size <= 0):
        raise ValueError("patch size, stride, and batch size must be positive.")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if args.num_examples <= 0 or args.dpi <= 0:
        raise ValueError("--num-examples and --dpi must be positive.")
    run(args)


if __name__ == "__main__":
    main()
