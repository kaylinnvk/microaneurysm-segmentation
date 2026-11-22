"""Regression tests for vectorized patch-analysis statistics."""

import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data_processing.datasets import PatchDataset


def _analysis_module():
    path = Path(__file__).parents[1] / "scripts" / "analyze_patches.py"
    spec = importlib.util.spec_from_file_location("analyze_patches", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_subset(root: Path) -> list[dict[str, str]]:
    rows = []
    for index, size in enumerate((320, 384)):
        image = np.zeros((size, size, 3), dtype=np.uint8)
        cv2.circle(image, (size // 2, size // 2), size // 2 - 15, (90, 140, 55), -1)
        mask = np.zeros((size, size), dtype=np.uint8)
        mask[40:45, 50:55] = 255
        mask[size - 70:size - 65, size - 80:size - 75] = 255
        image_path = root / "data/raw/ddr/images/train" / f"sample_{index}.png"
        mask_path = root / "data/raw/ddr/masks/train" / f"sample_{index}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(image_path)
        Image.fromarray(mask).save(mask_path)
        rows.append({"image_id": f"sample_{index}",
                     "image_path": image_path.relative_to(root).as_posix(),
                     "mask_path": mask_path.relative_to(root).as_posix()})
    manifest = root / "data/splits/ddr/train.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image_id", "image_path", "mask_path"))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _old_statistics(dataset):
    counts = np.asarray([int(dataset[index]["mask"].sum()) for index in range(len(dataset))])
    positive = counts[counts > 0]
    pixels = len(counts) * dataset.patch_size ** 2
    return {"total_patches": len(counts), "positive_patches": len(positive),
            "empty_patches": int((counts == 0).sum()),
            "positive_patch_percentage": 100 * len(positive) / len(counts),
            "ma_positive_pixel_ratio": counts.sum() / pixels,
            "ma_pixel_ratio_in_positive_patches": positive.sum() / (len(positive) * dataset.patch_size ** 2)}


def test_vectorized_analysis_matches_patchdataset_on_representative_subset(tmp_path):
    analysis = _analysis_module()
    rows = _write_subset(tmp_path)
    baseline, paper, audit = analysis.analyze_samples(rows, tmp_path, 256, 128, 256)
    expected_baseline = _old_statistics(PatchDataset(
        "ddr", "train", sampling="grid", patch_size=256, stride=128,
        preprocessing="baseline", root=tmp_path,
    ))
    expected_paper = _old_statistics(PatchDataset(
        "ddr", "train", sampling="grid", patch_size=256, stride=256,
        preprocessing="paper", root=tmp_path,
    ))
    assert baseline == expected_baseline
    assert paper == expected_paper
    assert audit["totals"]["images"] == len(rows)
    markdown, payload = analysis.save_report(
        tmp_path / "reports", baseline, paper, audit,
        {"completed_at": "2026-11-22T12:00:00+08:00", "split": "train",
         "image_count": len(rows), "patch_size": 256,
         "baseline_stride": 128, "paper_stride": 256,
         "elapsed_seconds": 1.25},
    )
    assert markdown.is_file() and payload.is_file()
    assert "Patch preprocessing analysis" in markdown.read_text(encoding="utf-8")
