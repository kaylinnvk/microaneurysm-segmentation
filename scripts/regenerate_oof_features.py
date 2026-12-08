"""Resumable coarse-only DDR OOF expanded-feature regeneration.

Frozen benefit labels are read only.  Each image is validated against its
stored seven coarse features before its atomic shard is published; only the
17 v4c additions are persisted in shards.  Patch U-Net is never imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import generate_patch_coordinates
from src.models.coarse_unet import CoarseUNet
from src.selection.expanded_features import extract_expanded_patch_features, feature_names

ROOT = Path(__file__).resolve().parents[1]
BASE_NAMES = tuple(feature_names("original"))
EXPANDED_NAMES = tuple(feature_names("v4c"))
ABS_TOL = {name: 2e-4 for name in BASE_NAMES}
ABS_TOL["prob_fraction_gt_0.5"] = 1e-4
REL_TOL = 1e-3


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_coarse(path: Path, device: torch.device) -> tuple[CoarseUNet, tuple[int, int]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint.get("settings", {})
    if not isinstance(settings.get("model"), dict):
        raise TypeError(f"Unsupported coarse checkpoint: {path}")
    model = CoarseUNet(**settings["model"])
    model.load_state_dict(checkpoint["model"])
    size = tuple(settings.get("image_size", ()))
    if len(size) != 2:
        raise ValueError(f"Invalid coarse image size: {path}")
    return model.to(device).eval(), size


def validate_base(regenerated: np.ndarray, stored: np.ndarray) -> list[dict]:
    if regenerated.shape != stored.shape or regenerated.shape[1] != len(BASE_NAMES):
        raise ValueError("Base feature shape mismatch")
    if not np.isfinite(regenerated).all():
        raise ValueError("Regenerated base features contain non-finite values")
    errors = np.abs(regenerated - stored)
    reports = []
    for column, name in enumerate(BASE_NAMES):
        reference, error = stored[:, column], errors[:, column]
        limit = np.maximum(ABS_TOL[name], REL_TOL * np.abs(reference))
        outside = int(np.count_nonzero(error > limit))
        reports.append({"feature": name, "max_abs": float(error.max()), "mean_abs": float(error.mean()), "p95_abs": float(np.quantile(error, .95)), "p99_abs": float(np.quantile(error, .99)), "outside": outside})
        if outside:
            raise ValueError(f"Base feature reproducibility failure for {name}: {outside} rows outside tolerance")
    return reports


def validate_alignment(npz: np.lib.npyio.NpzFile, rows: np.ndarray, image_id: str, fold: str, coordinates: list[tuple[int, int]]) -> None:
    if not len(rows) or not np.all(npz["image_ids"][rows] == image_id) or not np.all(npz["fold_ids"][rows] == fold):
        raise ValueError(f"Frozen row identity mismatch: {image_id}/{fold}")
    expected = np.asarray(coordinates, dtype=np.int32)
    if not np.array_equal(npz["coordinates"][rows], expected):
        raise ValueError(f"Candidate coordinates mismatch: {image_id}/{fold}")
    if len(np.unique(rows)) != len(rows):
        raise ValueError(f"Duplicate frozen rows: {image_id}/{fold}")


def source_hashes() -> dict[str, str]:
    names = ["src/models/coarse_unet.py", "src/data_processing/datasets.py", "src/data_processing/preprocessing.py", "src/data_processing/coordinates.py", "src/data_processing/patches.py", "src/selection/features.py", "src/selection/expanded_features.py", "scripts/regenerate_oof_features.py"]
    return {name: digest(ROOT / name) for name in names}


def run(args: argparse.Namespace) -> dict:
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    artifacts = ROOT / "artifacts/oof_coarse"
    original = ROOT / "outputs/selector/benefits_ddr_train.npz"
    sidecar = ROOT / "outputs/selector/benefits_ddr_train.npz.json"
    destination = ROOT / args.output
    metadata_path = destination.with_suffix(destination.suffix + ".json")
    parts = destination.with_name(destination.name + ".parts")
    if destination.exists() or metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite final dataset or metadata: {destination}")
    manifest_path = artifacts / "oof_folds.json"
    manifest = json.loads(manifest_path.read_text())
    labels = json.loads(sidecar.read_text())
    if digest(manifest_path) != labels["manifest_sha256"]:
        raise ValueError("Frozen sidecar manifest hash mismatch")
    folds = {fold["name"]: fold for fold in manifest["folds"]}
    checkpoint_hashes = {}
    for name in folds:
        path = artifacts / name / "best_dice.pt"
        actual, expected = digest(path), labels["folds"][name]["coarse_sha256"]
        if actual != expected:
            raise ValueError(f"Checkpoint provenance mismatch: {name}")
        checkpoint_hashes[name] = actual
    config = {"format": "expanded-oof-v4-v1", "manifest_sha256": digest(manifest_path), "source_hashes": source_hashes(), "checkpoint_hashes": checkpoint_hashes, "schema": "v4c", "feature_names": list(EXPANDED_NAMES), "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL}, "device": str(device), "threads": args.threads, "max_images": args.max_images}
    state_path = parts / "state.json"
    if parts.exists():
        if not state_path.is_file() or json.loads(state_path.read_text()) != config:
            raise ValueError(f"Resume configuration mismatch: {parts}")
    else:
        parts.mkdir(parents=True)
        atomic_json(state_path, config)
    with np.load(original, allow_pickle=False) as npz:
        if tuple(npz["feature_names"].tolist()) != BASE_NAMES:
            raise ValueError("Frozen base feature order is unexpected")
        image_order = list(dict.fromkeys(npz["image_ids"].tolist()))
        if args.max_images:
            image_order = image_order[:args.max_images]
        row_indices = {image_id: np.flatnonzero(npz["image_ids"] == image_id) for image_id in image_order}
        assigned = {image_id: str(npz["fold_ids"][indices[0]]) for image_id, indices in row_indices.items()}
        if any(not np.all(npz["fold_ids"][indices] == assigned[image_id]) for image_id, indices in row_indices.items()):
            raise ValueError("An image is assigned to multiple folds")
        samples = RetinalDataset("ddr", "train", mode="original", root=ROOT)
        index = {item["image_id"]: position for position, item in enumerate(samples.samples)}
        models, coarse_sets, reports, timings = {}, {}, [], []
        for ordinal, image_id in enumerate(image_order):
            shard = parts / f"{ordinal:06d}.npz"
            if shard.is_file():
                with np.load(shard, allow_pickle=False) as saved:
                    if (not np.array_equal(saved["rows"], row_indices[image_id]) or saved["extra"].shape != (len(row_indices[image_id]), 17) or saved["base_error"].shape != (len(row_indices[image_id]), 7)):
                        raise ValueError(f"Invalid existing shard: {shard}")
                continue
            fold = assigned[image_id]
            if fold not in folds or image_id not in folds[fold]["image_ids"]:
                raise ValueError(f"Manifest/frozen fold disagreement: {image_id}/{fold}")
            if fold not in models:
                models[fold], image_size = load_coarse(artifacts / fold / "best_dice.pt", device)
                coarse_sets[fold] = RetinalDataset("ddr", "train", mode="coarse", image_size=image_size, root=ROOT)
            sample = coarse_sets[fold][index[image_id]]
            if sample["image_id"] != image_id:
                raise RuntimeError("DDR sample order mismatch")
            started = time.perf_counter()
            with torch.inference_mode():
                logits = models[fold](sample["image"][None].to(device))
            inference_s = time.perf_counter() - started
            started = time.perf_counter()
            probabilities = restore_probability_map(torch.sigmoid(logits.float())[0].cpu(), sample["metadata"])
            coordinates = generate_patch_coordinates(tuple(probabilities.shape[-2:]), 256, 128)
            expanded = extract_expanded_patch_features(probabilities, coordinates, 256, "v4c").cpu().numpy()
            feature_s = time.perf_counter() - started
            rows = row_indices[image_id]
            validate_alignment(npz, rows, image_id, fold, coordinates)
            stored = npz["features"][rows]
            reports.extend({"image_id": image_id, "fold": fold, **report} for report in validate_base(expanded[:, :7], stored))
            # Atomic publish only after alignment and numerical validation succeed.
            atomic_npz(shard, rows=rows, extra=expanded[:, 7:].astype(np.float32, copy=False), base_error=np.abs(expanded[:, :7] - stored).astype(np.float32, copy=False))
            timings.append({"image_id": image_id, "fold": fold, "candidates": len(rows), "inference_seconds": inference_s, "feature_seconds": feature_s})
            print(f"[{ordinal + 1}/{len(image_order)}] {fold} {image_id}: {len(rows)} candidates", flush=True)
        extras = np.empty((sum(len(row_indices[key]) for key in image_order), 17), dtype=np.float32)
        base_errors = np.empty((len(extras), 7), dtype=np.float32)
        all_rows = np.concatenate([row_indices[key] for key in image_order])
        if len(np.unique(all_rows)) != len(all_rows):
            raise ValueError("Duplicate rows encountered while assembling")
        for ordinal, image_id in enumerate(image_order):
            with np.load(parts / f"{ordinal:06d}.npz", allow_pickle=False) as shard:
                extras[np.searchsorted(all_rows, shard["rows"])] = shard["extra"]
                base_errors[np.searchsorted(all_rows, shard["rows"])] = shard["base_error"]
        if args.max_images is None and (len(image_order) != 383 or len(all_rows) != 110461):
            raise ValueError("Full OOF row/image count mismatch")
        final_arrays = {key: npz[key] if args.max_images is None else npz[key][all_rows] for key in ("benefits", "train", "valid", "image_ids", "coordinates", "fold_ids")}
        final_arrays["features"] = np.concatenate((npz["features"] if args.max_images is None else npz["features"][all_rows], extras), axis=1)
        final_arrays["feature_names"] = np.asarray(EXPANDED_NAMES, dtype=str)
        atomic_npz(destination, **final_arrays)
    stored_base = (np.load(original, allow_pickle=False)["features"] if args.max_images is None else np.load(original, allow_pickle=False)["features"][all_rows])
    aggregate = []
    for column, name in enumerate(BASE_NAMES):
        error, reference = base_errors[:, column], stored_base[:, column]
        limit = np.maximum(ABS_TOL[name], REL_TOL * np.abs(reference))
        aggregate.append({"feature": name, "max_abs": float(error.max()), "mean_abs": float(error.mean()), "p95_abs": float(np.quantile(error, .95)), "p99_abs": float(np.quantile(error, .99)), "outside": int(np.count_nonzero(error > limit))})
    summary = {**config, "original_npz_sha256": digest(original), "original_sidecar_sha256": digest(sidecar), "images": len(image_order), "candidates": len(all_rows), "base_feature_validation": aggregate, "image_feature_validation": reports, "timings": timings, "partial": args.max_images is not None}
    atomic_json(metadata_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/selector/benefits_ddr_train_expanded_v4.npz")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-images", type=int, help="Smoke-test prefix; produces a partial dataset.")
    args = parser.parse_args()
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    result = run(args)
    print(json.dumps({"images": result["images"], "candidates": result["candidates"], "partial": result["partial"]}, sort_keys=True))


if __name__ == "__main__":
    main()
