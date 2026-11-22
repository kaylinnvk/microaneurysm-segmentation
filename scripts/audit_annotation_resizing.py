"""Audit MA-annotation survival under paper-preprocessing mask resize modes.

This script is diagnostic only.  It does not alter paper_preprocess, training,
datasets, or masks on disk.  ``area_any`` is an experimental comparison: it
marks an output pixel positive when any positive source-mask area contributes
to it, whereas production uses nearest-neighbour interpolation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_processing.datasets import PROJECT_ROOT, _read_manifest
from src.data_processing.preprocessing import paper_preprocess


def _binary(image: Image.Image | np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    return array.any(axis=2) if array.ndim == 3 else array > 0


def _labels(mask: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return labels, count - 1, stats


def transform_mask(mask: np.ndarray, metadata: dict, method: str) -> np.ndarray:
    """Apply paper crop/resize/pad geometry with a diagnostic mask policy."""
    if method not in {"nearest", "area_any"}:
        raise ValueError("method must be 'nearest' or 'area_any'")
    x0, y0, x1, y1 = metadata["crop_box"]
    top, left, _, _ = metadata["padding"]
    resized_h, resized_w = metadata["resized_size"]
    cropped = mask[y0:y1, x0:x1].astype(np.uint8)
    if method == "nearest":
        resized = cv2.resize(cropped, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        # INTER_AREA computes fractional source coverage on downsampling.
        # >0 preserves every source contribution; it may enlarge/merge labels.
        coverage = cv2.resize(cropped.astype(np.float32), (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        resized = coverage > 0.0
    canvas = np.zeros((metadata["canvas_size"], metadata["canvas_size"]), dtype=bool)
    canvas[top:top + resized_h, left:left + resized_w] = resized
    return canvas


def _component_projection(component: np.ndarray, metadata: dict, method: str) -> np.ndarray:
    return transform_mask(component, metadata, method)


def evaluate_method(original: np.ndarray, transformed: np.ndarray, metadata: dict,
                    method: str) -> tuple[dict, list[dict]]:
    labels, original_count, stats = _labels(original)
    transformed_labels, _, _ = _labels(transformed)
    missing, output_sources = [], {}
    x0, y0, x1, y1 = metadata["crop_box"]
    clipped_components = clipped_pixels = 0
    for component_id in range(1, original_count + 1):
        component = labels == component_id
        pixels = int(component.sum())
        retained_source_pixels = int(component[y0:y1, x0:x1].sum())
        excluded = pixels - retained_source_pixels
        if excluded:
            clipped_components += 1
            clipped_pixels += excluded
        projected = _component_projection(component, metadata, method)
        output_ids = np.unique(transformed_labels[projected])
        output_ids = output_ids[output_ids > 0]
        if not len(output_ids):
            reason = "cropped_out" if retained_source_pixels == 0 else "removed_by_resize"
            missing.append({"component": component_id, "pixels": pixels,
                            "bbox": stats[component_id].tolist(),
                            "retained_source_pixels": retained_source_pixels,
                            "excluded_pixels": excluded, "reason": reason})
        else:
            for output_id in output_ids:
                output_sources.setdefault(int(output_id), set()).add(component_id)
    merged_outputs = [sources for sources in output_sources.values() if len(sources) > 1]
    summary = {"original_components": original_count,
               "transformed_components": int(transformed_labels.max()),
               "original_positive_pixels": int(original.sum()),
               "transformed_positive_pixels": int(transformed.sum()),
               "crop_clipped_components": clipped_components,
               "crop_clipped_pixels": clipped_pixels,
               "retained_components": original_count - len(missing),
               "potentially_removed_components": len(missing),
               "merged_output_components": len(merged_outputs),
               "source_components_in_merged_outputs": sum(len(sources) for sources in merged_outputs),
               "positive_pixel_multiplier": (int(transformed.sum()) / int(original.sum())
                                             if original.any() else None)}
    return summary, missing


def _expected_bbox(bbox: list[int], metadata: dict) -> tuple[int, int, int, int]:
    x, y, width, height, _ = bbox
    crop_x, crop_y, _, _ = metadata["crop_box"]
    top, left, _, _ = metadata["padding"]
    sx, sy = metadata["scale_x"], metadata["scale_y"]
    return (round((x - crop_x) * sx + left), round((y - crop_y) * sy + top),
            max(1, round(width * sx)), max(1, round(height * sy)))


def save_lesion_panel(path: Path, original: np.ndarray, nearest: np.ndarray,
                      area_any: np.ndarray, lesion: dict, metadata: dict,
                      image_id: str) -> None:
    """Save one source-lesion panel with expected canvas location and size."""
    x, y, w, h, _ = lesion["bbox"]
    margin = max(20, max(w, h) * 4)
    oy0, oy1 = max(0, y - margin), min(original.shape[0], y + h + margin)
    ox0, ox1 = max(0, x - margin), min(original.shape[1], x + w + margin)
    px, py, pw, ph = _expected_bbox(lesion["bbox"], metadata)
    pmargin = max(20, max(pw, ph) * 4)
    py0, py1 = max(0, py - pmargin), min(nearest.shape[0], py + ph + pmargin)
    px0, px1 = max(0, px - pmargin), min(nearest.shape[1], px + pw + pmargin)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = ((original[oy0:oy1, ox0:ox1], "Original annotation"),
              (nearest[py0:py1, px0:px1], "Nearest-neighbor (production)"),
              (area_any[py0:py1, px0:px1], "Area-any (diagnostic)"))
    for axis, (panel, title) in zip(axes, panels):
        axis.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{image_id} | component #{lesion['component']} | original bbox x={x}, y={y}, w={w}, h={h} | {lesion['reason']}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _new_totals() -> dict:
    return {"images": 0, "original_components": 0, "original_positive_pixels": 0,
            "transformed_components": 0, "transformed_positive_pixels": 0,
            "retained_components": 0, "potentially_removed_components": 0,
            "merged_output_components": 0, "source_components_in_merged_outputs": 0,
            "crop_clipped_components": 0, "crop_clipped_pixels": 0}


def _accumulate(totals: dict, metrics: dict) -> None:
    totals["images"] += 1
    for key in totals:
        if key == "images":
            continue
        totals[key] += metrics[key]


def audit(samples: list[dict[str, str]], root: Path, output_dir: Path, max_panels: int) -> dict:
    totals = {"nearest": _new_totals(), "area_any": _new_totals()}
    flags, panels = [], 0
    for sample in tqdm(samples, desc="Auditing annotation resize", unit="image", dynamic_ncols=True):
        with Image.open(root / sample["image_path"]) as image_file, Image.open(root / sample["mask_path"]) as mask_file:
            rgb, mask = image_file.convert("RGB"), mask_file.copy()
        original = _binary(mask)
        _, current_mask, _, metadata = paper_preprocess(rgb, mask)
        nearest = _binary(current_mask)
        # Verify production's transformed mask exactly matches an independent
        # nearest-neighbour application of the recorded geometry.
        if not np.array_equal(nearest, transform_mask(original, metadata, "nearest")):
            raise RuntimeError(f"Nearest resize reproduction mismatch for {sample['image_id']}")
        area_any = transform_mask(original, metadata, "area_any")
        per_image = {}
        for method, transformed in (("nearest", nearest), ("area_any", area_any)):
            metrics, missing = evaluate_method(original, transformed, metadata, method)
            _accumulate(totals[method], metrics)
            per_image[method] = {"metrics": metrics, "missing": missing}
        if per_image["nearest"]["missing"]:
            flags.append({"image_id": sample["image_id"], **per_image})
            for lesion in per_image["nearest"]["missing"]:
                if panels >= max_panels:
                    break
                save_lesion_panel(output_dir / "lesion_panels" / f"{panels + 1:03d}_{sample['image_id']}_component_{lesion['component']}.png",
                                  original, nearest, area_any, lesion, metadata, sample["image_id"])
                panels += 1
    for method in totals:
        total = totals[method]
        total["positive_pixel_multiplier"] = (total["transformed_positive_pixels"] / total["original_positive_pixels"]
                                              if total["original_positive_pixels"] else None)
    return {"methods": totals, "nearest_flagged_images": flags, "lesion_panels_saved": panels}


def save_report(output_dir: Path, report: dict) -> tuple[Path, Path]:
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    base = output_dir / f"annotation_resize_audit_{stamp}"
    json_path, markdown_path = base.with_suffix(".json"), base.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Annotation resize audit", "", "## Method comparison", "",
             "| Metric | Nearest neighbor (production) | Area-any (diagnostic) |", "| --- | ---: | ---: |"]
    keys = ("original_components", "retained_components", "potentially_removed_components",
            "transformed_components", "original_positive_pixels", "transformed_positive_pixels",
            "positive_pixel_multiplier", "merged_output_components", "source_components_in_merged_outputs",
            "crop_clipped_components", "crop_clipped_pixels")
    labels = {key: key.replace("_", " ").capitalize() for key in keys}
    for key in keys:
        values = [report["methods"][method][key] for method in ("nearest", "area_any")]
        rendered = [f"{value:.6f}" if isinstance(value, float) else str(value) for value in values]
        lines.append(f"| {labels[key]} | {rendered[0]} | {rendered[1]} |")
    lines.extend(["", "## Interpretation", "",
                  "Component-count differences are not treated as loss. A source component is potentially removed only when its own geometrically transformed footprint overlaps no output annotation.",
                  f"", f"Representative nearest-neighbor loss panels: {report['lesion_panels_saved']} (`lesion_panels/`).",
                  f"", f"Execution time: {report['elapsed_seconds']:.2f} seconds."])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return markdown_path, json_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--output-dir", default="outputs/annotation_resize_audit")
    parser.add_argument("--max-panels", type=int, default=12)
    args = parser.parse_args()
    if args.max_panels < 0:
        parser.error("--max-panels must be nonnegative")
    samples = _read_manifest(PROJECT_ROOT / "data" / "splits" / "ddr" / f"{args.split}.csv")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = audit(samples, PROJECT_ROOT, output_dir, args.max_panels)
    report.update({"completed_at": datetime.now().astimezone().isoformat(), "split": args.split,
                   "images": len(samples), "elapsed_seconds": time.perf_counter() - started,
                   "nearest_reproduction_verified": True})
    markdown_path, json_path = save_report(output_dir, report)
    print(f"Saved report: {markdown_path}")
    print(f"Saved data: {json_path}")
