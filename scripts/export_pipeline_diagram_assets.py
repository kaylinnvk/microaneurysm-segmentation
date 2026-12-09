"""Export clean pipeline-diagram assets from frozen DDR predictions only.

This script reads an existing test image, the frozen V4b K=5 selection record,
and the corresponding prediction cache.  It performs no model inference.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "pipeline_diagram_assets"
IMAGE_ID = "20170506085734414"
PATCH_SIZE = 256
K = 5
ALPHA = 0.5
THRESHOLD = 0.5


def tensor2d(value) -> np.ndarray:
    value = np.asarray(torch.as_tensor(value).detach().cpu())
    while value.ndim > 2:
        value = value[0]
    return value


def image_path() -> Path:
    with (ROOT / "data/splits/ddr/test.csv").open(newline="", encoding="utf-8") as handle:
        row = next(row for row in csv.DictReader(handle) if row["image_id"] == IMAGE_ID)
    return ROOT / row["image_path"]


def save_rgb(name: str, image: np.ndarray) -> None:
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(OUT / name)


def save_probability(name: str, probability: np.ndarray) -> None:
    # Fixed [0, 1] normalisation makes all probability assets comparable.
    plt.imsave(OUT / name, np.clip(probability, 0, 1), cmap="magma", vmin=0, vmax=1)


def preprocess_1024(rgb: np.ndarray) -> np.ndarray:
    """The saved coarse-input geometry: aspect-ratio resize and black padding."""
    h, w = rgb.shape[:2]
    scale = min(1024 / w, 1024 / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.zeros((1024, 1024, 3), dtype=np.uint8)
    left, top = (1024 - nw) // 2, (1024 - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def display_overlay(rgb: np.ndarray, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Display-only lesion enlargement: blue GT, green prediction, yellow overlap."""
    out = rgb.astype(np.float32).copy()
    kernel = np.ones((7, 7), np.uint8)
    gt = cv2.dilate((target > 0).astype(np.uint8), kernel, iterations=1).astype(bool)
    pred = cv2.dilate((prediction > 0).astype(np.uint8), kernel, iterations=1).astype(bool)
    green, blue, yellow = np.array([0, 220, 100]), np.array([45, 105, 235]), np.array([245, 210, 35])
    out[gt & ~pred] = .35 * out[gt & ~pred] + .65 * blue
    out[pred & ~gt] = .35 * out[pred & ~gt] + .65 * green
    out[pred & gt] = .25 * out[pred & gt] + .75 * yellow
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / "predictions/ddr_test_final_frozen/images" / f"{IMAGE_ID}.pt"
    record_path = ROOT / "outputs/ddr_test_frozen_v4b_hybrid/intermediate/images" / f"{IMAGE_ID}.json"
    cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    row = next(row for row in record["rows"] if row["selector"] == "learned" and row["requested_budget"] == K)
    if row["fusion_alpha"] != ALPHA or row["threshold"] != THRESHOLD:
        raise ValueError("Frozen V4b record does not match the declared fusion/threshold")
    indices = [int(index) for index in row["selected_indices"]]
    candidates = [tuple(map(int, xy)) for xy in cached["candidate_coordinates"]]
    selected = [candidates[index] for index in indices]
    if len(selected) != K or len(set(selected)) != K:
        raise ValueError("Expected five distinct frozen V4b selections")

    rgb = np.asarray(Image.open(image_path()).convert("RGB"))
    coarse, target = tensor2d(cached["coarse_probs"]), tensor2d(cached["target"])
    individual = np.asarray(torch.as_tensor(cached["individual_patch_probs"]).detach().cpu())
    h, w = rgb.shape[:2]
    if coarse.shape != (h, w) or target.shape != (h, w):
        raise ValueError("Frozen probability or target map is not in native image coordinates")
    if not all(0 <= x and 0 <= y and x + PATCH_SIZE <= w and y + PATCH_SIZE <= h for x, y in selected):
        raise ValueError("A frozen selected patch is outside the native image")

    # Reconstruct only from saved individual patch probabilities at saved V4b
    # coordinates, then use the production uniform-overlap fusion rule.
    patch_sum, patch_count = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for index, (x, y) in zip(indices, selected):
        probability = tensor2d(individual[index])
        patch_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += probability
        patch_count[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1
    refined = coarse.copy()
    covered = patch_count > 0
    refined[covered] = patch_sum[covered] / patch_count[covered]
    final_probability = coarse.copy()
    final_probability[covered] = ALPHA * coarse[covered] + (1 - ALPHA) * refined[covered]
    final_mask = final_probability >= THRESHOLD

    save_rgb("01_original_rgb.png", rgb)
    save_rgb("02_preprocessed_rgb.png", preprocess_1024(rgb))
    save_probability("03_coarse_probability.png", coarse)
    grid = rgb.copy()
    for x, y in candidates:
        cv2.rectangle(grid, (x, y), (x + PATCH_SIZE - 1, y + PATCH_SIZE - 1), (220, 165, 40), 1)
    save_rgb("04_candidate_grid.png", grid)
    selection = rgb.copy()
    for rank, (x, y) in enumerate(selected, start=1):
        cv2.rectangle(selection, (x, y), (x + PATCH_SIZE - 1, y + PATCH_SIZE - 1), (255, 205, 35), 5)
        cv2.putText(selection, str(rank), (x + 8, y + 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 205, 35), 2, cv2.LINE_AA)
    save_rgb("05_selected_patches_overlay.png", selection)
    for rank, (index, (x, y)) in enumerate(zip(indices, selected), start=1):
        save_rgb(f"06_rgb_patch_{rank:02d}.png", rgb[y:y + PATCH_SIZE, x:x + PATCH_SIZE])
        save_probability(f"06_patch_probability_{rank:02d}.png", tensor2d(individual[index]))
    save_probability("07_final_probability.png", final_probability)
    Image.fromarray((final_mask * 255).astype(np.uint8)).save(OUT / "08_final_binary_mask.png")
    save_rgb("09_final_prediction_overlay.png", display_overlay(rgb, final_mask, target))
    Image.fromarray((target > 0).astype(np.uint8) * 255).save(OUT / "10_ground_truth.png")

    metadata = {
        "image_id": IMAGE_ID,
        "dataset": "DDR held-out frozen test",
        "selector": "V4b (saved selector label: learned)",
        "requested_budget_K": K,
        "selected_candidate_indices": indices,
        "selected_native_xy_coordinates": [{"rank": rank, "x": x, "y": y, "size": PATCH_SIZE} for rank, (x, y) in enumerate(selected, start=1)],
        "fusion_alpha": ALPHA,
        "threshold": THRESHOLD,
        "probability_rendering": {"colormap": "magma", "vmin": 0.0, "vmax": 1.0, "applies_to": ["03_coarse_probability.png", "06_patch_probability_*.png", "07_final_probability.png"]},
        "overlay_rendering": "Display-only 7x7 dilation: blue=ground truth, green=prediction, yellow=overlap. Predictions and saved metrics are unchanged.",
        "sources": {"rgb": str(image_path().relative_to(ROOT)), "cache": str(cache_path.relative_to(ROOT)), "selection_record": str(record_path.relative_to(ROOT))},
        "note": "Final probability is reconstructed from frozen V4b-selected individual patch probabilities using saved coordinates and uniform overlap averaging; no model inference was run."
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(list(OUT.glob('*.png')))} PNG assets for {IMAGE_ID} to {OUT}")


if __name__ == "__main__":
    main()
