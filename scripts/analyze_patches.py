"""Compare baseline and paper-preprocessed DDR patches efficiently.

This diagnostic reads each source image once. It neither writes processed data
nor changes training, patch extraction, or preprocessing behavior.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_processing.datasets import PROJECT_ROOT, _read_manifest
from src.data_processing.patches import generate_patch_coordinates
from src.data_processing.preprocessing import paper_preprocess


def _binary_mask(mask: Image.Image) -> np.ndarray:
    array = np.asarray(mask)
    return array.any(axis=2) if array.ndim == 3 else array > 0


def _patch_counts(mask: np.ndarray, patch_size: int, stride: int) -> np.ndarray:
    """Return MA-pixel counts for the repository's complete patch grid.

    The coordinate generator is shared with PatchDataset. A summed-area table
    computes each crop sum without extracting or decoding one patch at a time.
    """
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    coordinates = np.asarray(
        generate_patch_coordinates(mask.shape, patch_size, stride), dtype=np.intp
    )
    integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    x, y = coordinates[:, 0], coordinates[:, 1]
    return integral[y + patch_size, x + patch_size] - integral[y, x + patch_size] - integral[y + patch_size, x] + integral[y, x]


def _reference_patch_counts(mask: np.ndarray, patch_size: int, stride: int) -> np.ndarray:
    """Slow extraction reference retained for tests of the vectorized path."""
    return np.asarray([
        mask[y:y + patch_size, x:x + patch_size].sum()
        for x, y in generate_patch_coordinates(mask.shape, patch_size, stride)
    ], dtype=np.int64)


def _new_statistics() -> dict:
    return {"total_patches": 0, "positive_patches": 0, "ma_pixels": 0}


def _add_counts(statistics: dict, counts: np.ndarray) -> None:
    statistics["total_patches"] += len(counts)
    statistics["positive_patches"] += int((counts > 0).sum())
    statistics["ma_pixels"] += int(counts.sum())


def _finalize_statistics(statistics: dict, patch_size: int) -> dict:
    total = statistics["total_patches"]
    positive = statistics["positive_patches"]
    pixels = total * patch_size ** 2
    return {
        "total_patches": total,
        "positive_patches": positive,
        "empty_patches": total - positive,
        "positive_patch_percentage": 100 * positive / total if total else 0.0,
        "ma_positive_pixel_ratio": statistics["ma_pixels"] / pixels if pixels else 0.0,
        "ma_pixel_ratio_in_positive_patches": (
            statistics["ma_pixels"] / (positive * patch_size ** 2) if positive else 0.0
        ),
    }


def _component_labels(mask: np.ndarray) -> tuple[np.ndarray, int]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return labels, count - 1


def _project_component(component: np.ndarray, metadata: dict) -> np.ndarray:
    """Apply the paper crop/resize/pad geometry to one source component."""
    canvas = metadata["canvas_size"]
    x0, y0, x1, y1 = metadata["crop_box"]
    top, left, _, _ = metadata["padding"]
    resized_h, resized_w = metadata["resized_size"]
    cropped = component[y0:y1, x0:x1].astype(np.uint8)
    projected = np.zeros((canvas, canvas), dtype=np.uint8)
    if cropped.any():
        resized = cv2.resize(cropped, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
        projected[top:top + resized_h, left:left + resized_w] = resized
    return projected


def _new_audit() -> dict:
    return {"totals": {"images": 0, "original_components": 0,
                         "transformed_components": 0,
                         "potentially_missing_components": 0,
                         "crop_clipped_components": 0,
                         "crop_clipped_pixels": 0},
            "flagged_images": []}


def _audit_image(audit: dict, image_id: str, original: np.ndarray,
                 transformed: np.ndarray, metadata: dict) -> None:
    """Update audit using the already-computed paper mask for this source image."""
    totals = audit["totals"]
    labels, original_count = _component_labels(original)
    _, transformed_count = _component_labels(transformed)
    totals["images"] += 1
    totals["original_components"] += original_count
    totals["transformed_components"] += transformed_count
    x0, y0, x1, y1 = metadata["crop_box"]
    missing, clipped_components, clipped_pixels = [], 0, 0
    for component_id in range(1, original_count + 1):
        component = labels == component_id
        total_pixels = int(component.sum())
        retained_pixels = int(component[y0:y1, x0:x1].sum())
        excluded = total_pixels - retained_pixels
        if excluded:
            clipped_components += 1
            clipped_pixels += excluded
        projected = _project_component(component, metadata)
        if not np.any(projected & transformed):
            reason = "cropped_out" if retained_pixels == 0 else "removed_by_resize"
            missing.append({"component": component_id, "pixels": total_pixels, "reason": reason})
    totals["potentially_missing_components"] += len(missing)
    totals["crop_clipped_components"] += clipped_components
    totals["crop_clipped_pixels"] += clipped_pixels
    if missing or clipped_pixels:
        audit["flagged_images"].append({
            "image_id": image_id, "missing": missing,
            "crop_clipped_pixels": clipped_pixels,
            "original_components": original_count,
            "transformed_components": transformed_count,
        })


def analyze_samples(samples: list[dict[str, str]], root: Path, patch_size: int,
                    baseline_stride: int, paper_stride: int) -> tuple[dict, dict, dict]:
    """Compute both patch summaries and annotation audit in one image-level pass."""
    baseline, paper, audit = _new_statistics(), _new_statistics(), _new_audit()
    for sample in tqdm(samples, desc="Analyzing images", unit="image", dynamic_ncols=True):
        image_path, mask_path = root / sample["image_path"], root / sample["mask_path"]
        with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
            original_image = image_file.convert("RGB")
            original_mask_image = mask_file.copy()
        original_mask = _binary_mask(original_mask_image)
        _add_counts(baseline, _patch_counts(original_mask, patch_size, baseline_stride))

        # This is deliberately the same single paper_preprocess call used by
        # both paper patch counting and annotation-preservation auditing.
        _, transformed_mask_image, _, metadata = paper_preprocess(
            original_image, original_mask_image
        )
        transformed_mask = _binary_mask(transformed_mask_image)
        _add_counts(paper, _patch_counts(transformed_mask, patch_size, paper_stride))
        _audit_image(audit, sample["image_id"], original_mask, transformed_mask, metadata)
    return (_finalize_statistics(baseline, patch_size),
            _finalize_statistics(paper, patch_size), audit)


def _print_comparison(baseline: dict, paper: dict) -> None:
    print("\n" + _comparison_markdown(baseline, paper))


def _comparison_markdown(baseline: dict, paper: dict) -> str:
    lines = ["| Metric | Baseline | Paper preprocessing |", "| --- | ---: | ---: |"]
    rows = (
        ("Total patches", "total_patches", "d"),
        ("MA-positive patches", "positive_patches", "d"),
        ("Empty-MA patches", "empty_patches", "d"),
        ("Positive-patch percentage", "positive_patch_percentage", ".2f"),
        ("Overall MA-positive pixel ratio", "ma_positive_pixel_ratio", ".6f"),
        ("MA-positive pixel ratio in positive patches", "ma_pixel_ratio_in_positive_patches", ".6f"),
    )
    for label, key, spec in rows:
        suffix = "%" if key == "positive_patch_percentage" else ""
        lines.append(f"| {label} | {baseline[key]:{spec}}{suffix} | {paper[key]:{spec}}{suffix} |")
    return "\n".join(lines)


def _print_annotation_audit(audit: dict) -> None:
    print("\n" + _annotation_audit_markdown(audit))


def _annotation_audit_markdown(audit: dict) -> str:
    totals, flagged = audit["totals"], audit["flagged_images"]
    lines = ["| Annotation audit (paper transform) | Count |", "| --- | ---: |"]
    for label, key in (
        ("Images compared", "images"), ("Original MA components", "original_components"),
        ("Transformed MA components", "transformed_components"),
        ("Potentially missing source components", "potentially_missing_components"),
        ("Crop-clipped source components", "crop_clipped_components"),
        ("Crop-clipped MA pixels", "crop_clipped_pixels"),
    ):
        lines.append(f"| {label} | {totals[key]} |")
    if not flagged:
        lines.extend(["", "No images were flagged for missing or crop-clipped MA annotations."])
        return "\n".join(lines)
    lines.extend([
        "", "Flagged images (component-count differences alone are not flags):",
        "| Image ID | Potentially missing components | Crop-clipped MA pixels | Components: original -> transformed |",
        "| --- | --- | ---: | ---: |",
    ])
    for row in flagged:
        missing = ", ".join(f"#{item['component']} ({item['reason']}, {item['pixels']} px)" for item in row["missing"]) or "none"
        lines.append(f"| {row['image_id']} | {missing} | {row['crop_clipped_pixels']} | {row['original_components']} -> {row['transformed_components']} |")
    return "\n".join(lines)


def save_report(output_dir: Path, baseline: dict, paper: dict, audit: dict,
                run_config: dict) -> tuple[Path, Path]:
    """Persist an immutable Markdown summary and complete JSON run record."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    base = output_dir / f"patch_analysis_{stamp}"
    report = {"run": run_config, "baseline": baseline, "paper": paper, "annotation_audit": audit}
    json_path = base.with_suffix(".json")
    markdown_path = base.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(
        "# Patch preprocessing analysis\n\n"
        f"- Completed: {run_config['completed_at']}\n"
        f"- DDR split: {run_config['split']} ({run_config['image_count']} images)\n"
        f"- Patch geometry: baseline {run_config['patch_size']}/{run_config['baseline_stride']}; "
        f"paper {run_config['patch_size']}/{run_config['paper_stride']}\n"
        f"- Execution time: {run_config['elapsed_seconds']:.2f} seconds\n\n"
        "## Patch comparison\n\n" + _comparison_markdown(baseline, paper)
        + "\n\n## Annotation preservation audit\n\n" + _annotation_audit_markdown(audit)
        + "\n",
        encoding="utf-8",
    )
    return markdown_path, json_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=("train",))
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--baseline-stride", type=int, default=128)
    parser.add_argument("--paper-stride", type=int, default=256)
    parser.add_argument("--output-dir", default="outputs/patch_analysis",
                        help="Directory for timestamped Markdown and JSON reports.")
    args = parser.parse_args()
    if min(args.patch_size, args.baseline_stride, args.paper_stride) <= 0:
        parser.error("patch size and strides must be positive")
    if args.baseline_stride > args.patch_size or args.paper_stride > args.patch_size:
        parser.error("strides must not exceed patch size")

    samples = _read_manifest(PROJECT_ROOT / "data" / "splits" / "ddr" / "train.csv")
    print(f"[patch-analysis] Comparing {len(samples)} DDR training images once each.", flush=True)
    started = time.perf_counter()
    baseline, paper, audit = analyze_samples(
        samples, PROJECT_ROOT, args.patch_size, args.baseline_stride, args.paper_stride
    )
    elapsed = time.perf_counter() - started
    _print_comparison(baseline, paper)
    _print_annotation_audit(audit)
    run_config = {"completed_at": datetime.now().astimezone().isoformat(),
                  "split": args.split, "image_count": len(samples),
                  "patch_size": args.patch_size, "baseline_stride": args.baseline_stride,
                  "paper_stride": args.paper_stride, "elapsed_seconds": elapsed}
    markdown_path, json_path = save_report(
        Path(args.output_dir), baseline, paper, audit, run_config
    )
    print(f"\n[patch-analysis] Total execution time: {elapsed:.2f} seconds.")
    print(f"[patch-analysis] Saved report: {markdown_path}")
    print(f"[patch-analysis] Saved data: {json_path}")
