"""Six-image, coarse-only reproducibility preflight for frozen DDR OOF labels.

This deliberately never opens Patch U-Net checkpoints and never writes the
benefit NPZ.  It replays the source-revision coarse preprocessing and legacy
seven-feature implementation so expanded coarse-only schemas can be assessed
without changing the frozen labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import generate_patch_coordinates
from src.models.coarse_unet import CoarseUNet
from src.selection.expanded_features import extract_expanded_patch_features

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("prob_max", "prob_mean", "prob_std", "prob_p90", "prob_fraction_gt_0.5", "entropy_mean", "entropy_max")
# CPU replay of a CUDA checkpoint is not bit-identical.  These bounds are well
# above expected float32 convolution/reduction noise but still far below a
# meaningful probability/entropy change.  Fractions change in 1/65536 steps.
ABS_TOL = {name: 2e-4 for name in FEATURES}
ABS_TOL["prob_fraction_gt_0.5"] = 1e-4
REL_TOL = 1e-3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def legacy_features(probabilities: torch.Tensor, coordinates: list[tuple[int, int]], patch_size: int) -> torch.Tensor:
    """Faithful pre-vectorisation implementation from 50148f65."""
    eps = torch.finfo(probabilities.dtype).eps
    clipped = probabilities.clamp(eps, 1 - eps)
    entropy = -(clipped * torch.log(clipped) + (1 - clipped) * torch.log1p(-clipped))
    rows = []
    for x, y in coordinates:
        patch = probabilities[0, y:y + patch_size, x:x + patch_size]
        ent = entropy[0, y:y + patch_size, x:x + patch_size]
        rows.append(torch.stack((patch.max(), patch.mean(), patch.std(unbiased=False), torch.quantile(patch.flatten(), .9), (patch > .5).to(patch.dtype).mean(), ent.mean(), ent.max())))
    return torch.stack(rows)


def choose_representatives(manifest: dict, npz: np.lib.npyio.NpzFile, root: Path) -> dict[str, str]:
    """Stable per-fold choice: maximize resolution/feature-distribution spread."""
    selected = {}
    for fold in manifest["folds"]:
        candidates = sorted(fold["image_ids"])
        scores = []
        for image_id in candidates:
            rows = np.flatnonzero(npz["image_ids"] == image_id)
            image_path = root / next(r["image_path"] for r in csv.DictReader((root / "artifacts/oof_coarse/ddr_train_paths.csv").open()) if r["image_id"] == image_id)
            from PIL import Image
            with Image.open(image_path) as image:
                pixels = image.width * image.height
            values = npz["features"][rows]
            # Log resolution and high-probability tail distinguish representative cases.
            scores.append((float(np.log(pixels) + values[:, 0].mean() + values[:, 3].std()), image_id))
        selected[fold["name"]] = max(scores)[1]
    return selected


def load_model(path: Path, device: torch.device) -> tuple[CoarseUNet, tuple[int, int]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = CoarseUNet(**checkpoint["settings"]["model"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), tuple(checkpoint["settings"]["image_size"])


def statistics(error: np.ndarray, reference: np.ndarray, regenerated: np.ndarray, name: str) -> dict:
    meaningful = np.abs(reference) > 1e-6
    relative = error[meaningful] / np.abs(reference[meaningful])
    limit = np.maximum(ABS_TOL[name], REL_TOL * np.abs(reference))
    return {"max_abs": float(error.max()), "mean_abs": float(error.mean()), "median_abs": float(np.median(error)), "p95_abs": float(np.quantile(error, .95)), "p99_abs": float(np.quantile(error, .99)), "max_rel": float(relative.max()) if relative.size else None, "mean_rel": float(relative.mean()) if relative.size else None, "correlation": float(np.corrcoef(reference, regenerated)[0, 1]) if np.std(reference) and np.std(regenerated) else None, "outside": int((error > limit).sum()), "outside_fraction": float((error > limit).mean()), "nonfinite": int((~np.isfinite(regenerated)).sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/oof_feature_preflight_20261205")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out = ROOT / args.output
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite preflight output: {out}")
    out.mkdir(parents=True)
    artifact = ROOT / "artifacts/oof_coarse"
    manifest = json.loads((artifact / "oof_folds.json").read_text())
    with np.load(ROOT / "outputs/selector/benefits_ddr_train.npz", allow_pickle=False) as npz:
        representatives = choose_representatives(manifest, npz, ROOT)
        datasets: dict[tuple[int, int], RetinalDataset] = {}
        index = {row["image_id"]: i for i, row in enumerate(RetinalDataset("ddr", "train", mode="original", root=ROOT).samples)}
        rows_out, runtimes, summary_images = [], [], []
        tracemalloc.start()
        for fold in manifest["folds"]:
            name, image_id = fold["name"], representatives[fold["name"]]
            checkpoint_path = artifact / name / "best_dice.pt"
            expected = json.loads((ROOT / "outputs/selector/benefits_ddr_train.npz.json").read_text())["folds"][name]["coarse_sha256"]
            if sha256(checkpoint_path) != expected:
                raise RuntimeError(f"Checkpoint hash mismatch: {checkpoint_path}")
            started = time.perf_counter(); model, image_size = load_model(checkpoint_path, device); load_s = time.perf_counter() - started
            if image_size not in datasets:
                datasets[image_size] = RetinalDataset("ddr", "train", mode="coarse", image_size=image_size, root=ROOT)
            sample = datasets[image_size][index[image_id]]
            start = time.perf_counter()
            with torch.inference_mode(): logits = model(sample["image"][None].to(device))
            infer_s = time.perf_counter() - start
            start = time.perf_counter(); probabilities = restore_probability_map(torch.sigmoid(logits.float())[0].cpu(), sample["metadata"]); restore_s = time.perf_counter() - start
            coordinates = generate_patch_coordinates(tuple(probabilities.shape[-2:]), 256, 128)
            stored_rows = np.flatnonzero((npz["image_ids"] == image_id) & (npz["fold_ids"] == name))
            stored_coordinates = npz["coordinates"][stored_rows]
            if not np.array_equal(stored_coordinates, np.asarray(coordinates, dtype=np.int32)):
                raise RuntimeError(f"Coordinate mismatch for {image_id}")
            start = time.perf_counter(); original = legacy_features(probabilities, coordinates, 256).numpy(); feature_s = time.perf_counter() - start
            timings = {"v4a": None, "v4b": None, "v4c": None}
            for schema in timings:
                start = time.perf_counter(); extract_expanded_patch_features(probabilities, coordinates, 256, schema); timings[schema] = time.perf_counter() - start
            reference = npz["features"][stored_rows]
            for column, feature in enumerate(FEATURES):
                record = {"fold": name, "image_id": image_id, "feature": feature, "candidate_count": len(coordinates), **statistics(np.abs(original[:, column] - reference[:, column]), reference[:, column], original[:, column], feature)}
                rows_out.append(record)
            _, peak = tracemalloc.get_traced_memory()
            runtimes.append({"fold": name, "image_id": image_id, "candidate_count": len(coordinates), "checkpoint_load_seconds": load_s, "coarse_inference_seconds": infer_s, "restore_seconds": restore_s, "original_features_seconds": feature_s, "v4a_seconds": timings["v4a"], "v4b_seconds": timings["v4b"], "v4c_seconds": timings["v4c"], "tracemalloc_peak_bytes": peak})
            summary_images.append({"fold": name, "image_id": image_id, "checkpoint_sha256": expected, "candidate_count": len(coordinates)})
        tracemalloc.stop()
    fields = list(rows_out[0]);
    with (out / "feature_reproduction.csv").open("w", newline="", encoding="utf-8") as stream: writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows_out)
    with (out / "runtime_benchmark.csv").open("w", newline="", encoding="utf-8") as stream: writer = csv.DictWriter(stream, fieldnames=list(runtimes[0])); writer.writeheader(); writer.writerows(runtimes)
    failed = [row for row in rows_out if row["outside"] or row["nonfinite"]]
    mean = lambda key: float(np.mean([r[key] for r in runtimes]))
    summary = {"recommendation": "PASS" if not failed else "FAIL", "source_revision": manifest["git_revision"], "device": str(device), "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL}, "representatives": summary_images, "failed_feature_records": len(failed), "estimated_383_image_seconds": {key: mean(key) * 383 for key in ("coarse_inference_seconds", "restore_seconds", "original_features_seconds", "v4a_seconds", "v4b_seconds", "v4c_seconds")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = ["# Coarse-only OOF reproducibility preflight", "", f"Recommendation: **{summary['recommendation']}**", "", "Six deterministic representatives were selected (one per fold). Patch U-Net inference and benefit-label generation were not performed.", "", f"Feature records outside tolerance: {len(failed)} / {len(rows_out)}.", "", "See `feature_reproduction.csv`, `runtime_benchmark.csv`, and `summary.json` for numerical detail."]
    (out / "preflight_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
