"""Generate selector features and benefit labels from DDR OOF predictions."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import extract_patch, generate_patch_coordinates
from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet
from src.selection.benefits import calculate_patch_benefits_for_patches
from src.selection.features import FEATURE_NAMES, extract_patch_features, feature_matrix
from src.training.checkpoints import checkpoint_evaluation_settings


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _load_fold_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not isinstance(payload.get("folds"), list):
        raise TypeError("Fold manifest must contain a 'folds' list")
    if not payload["folds"]:
        raise ValueError("Fold manifest must define at least one fold")
    return payload


def _validate_fold_manifest(
    payload: dict[str, Any],
    train_image_ids: set[str],
    selection_image_ids: set[str] | None = None,
) -> tuple[dict[str, dict], set[str], set[str]]:
    """Validate OOF provenance and disjoint image-level MLP splits."""
    allowed_selection_ids = (
        train_image_ids if selection_image_ids is None else selection_image_ids
    )
    selector_train_values = payload.get("selector_train_image_ids")
    selector_valid_values = payload.get("selector_valid_image_ids")
    if not isinstance(selector_train_values, list) or not isinstance(
        selector_valid_values, list
    ):
        raise TypeError(
            "Manifest must list selector_train_image_ids and selector_valid_image_ids"
        )
    if any(
        not isinstance(image_id, str) or not image_id
        for image_id in selector_train_values + selector_valid_values
    ):
        raise ValueError("Selector image IDs must be nonempty strings")
    selector_train = set(selector_train_values)
    selector_valid = set(selector_valid_values)
    if not selector_train or not selector_valid:
        raise ValueError(
            "Manifest must include nonempty selector_train_image_ids and "
            "selector_valid_image_ids"
        )
    if selector_train & selector_valid:
        raise ValueError("Selector train and validation image IDs overlap")

    assigned: dict[str, dict] = {}
    folds = payload["folds"]
    names = set()
    for fold in folds:
        if not isinstance(fold, dict):
            raise TypeError("Each fold must be a JSON object")
        name = fold.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Each fold needs a unique nonempty name")
        names.add(name)

        image_ids = fold.get("image_ids")
        if not isinstance(image_ids, list) or not image_ids:
            raise ValueError(f"Fold {name} must list image_ids")
        if any(not isinstance(image_id, str) or not image_id for image_id in image_ids):
            raise ValueError(f"Fold {name} image IDs must be nonempty strings")
        if len(image_ids) != len(set(image_ids)):
            raise ValueError(f"Fold {name} has duplicate image IDs")
        for checkpoint_key in ("coarse_checkpoint", "patch_checkpoint"):
            if (
                not isinstance(fold.get(checkpoint_key), str)
                or not fold[checkpoint_key]
            ):
                raise ValueError(f"Fold {name} must specify {checkpoint_key}")

        model_provenance = {}
        for model_name in ("coarse", "patch"):
            training_key = f"{model_name}_training_image_ids"
            selection_key = f"{model_name}_selection_image_ids"
            training_values = fold.get(training_key)
            selection_values = fold.get(selection_key)
            if not isinstance(training_values, list) or not isinstance(
                selection_values, list
            ):
                raise TypeError(
                    f"Fold {name} must explicitly list {training_key} and "
                    f"{selection_key} (use [] when no selection set applies)"
                )
            if any(
                not isinstance(image_id, str) or not image_id
                for image_id in training_values + selection_values
            ):
                raise ValueError(
                    f"Fold {name} {model_name} provenance IDs must be nonempty strings"
                )
            if len(training_values) != len(set(training_values)) or len(
                selection_values
            ) != len(set(selection_values)):
                raise ValueError(
                    f"Fold {name} {model_name} provenance IDs must be unique"
                )
            model_provenance[model_name] = (
                set(training_values),
                set(selection_values),
            )

        for model_name, (training_ids, selection_ids) in model_provenance.items():
            if not training_ids:
                raise ValueError(
                    f"Fold {name} must declare {model_name}_training_image_ids"
                )
            if not training_ids.issubset(train_image_ids):
                raise ValueError(
                    f"Fold {name} {model_name}_training_image_ids may contain "
                    "only DDR train image IDs"
                )
            if not selection_ids.issubset(allowed_selection_ids):
                raise ValueError(
                    f"Fold {name} {model_name}_selection_image_ids contain "
                    "unknown DDR image IDs"
                )
            target_overlap = set(image_ids) & (training_ids | selection_ids)
            if target_overlap:
                raise ValueError(
                    f"Fold {name} is not out-of-fold for {model_name}; "
                    f"target IDs appear in training/selection provenance: "
                    f"{sorted(target_overlap)[:5]}"
                )

        for image_id in image_ids:
            if image_id not in train_image_ids:
                raise ValueError(
                    f"Fold {name} contains non-DDR-train image ID {image_id!r}"
                )
            if image_id in assigned:
                raise ValueError(f"Image {image_id!r} is assigned to multiple folds")
            if image_id not in selector_train | selector_valid:
                raise ValueError(f"Image {image_id!r} has no selector train/valid role")
            assigned[image_id] = fold

    if set(assigned) != selector_train | selector_valid:
        missing = (selector_train | selector_valid) - set(assigned)
        unexpected = set(assigned) - (selector_train | selector_valid)
        raise ValueError(
            "Fold assignments must exactly cover selector train/valid IDs; "
            f"missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}"
        )
    if not (selector_train | selector_valid).issubset(train_image_ids):
        raise ValueError("Selector target IDs must all belong to DDR train")

    return assigned, selector_train, selector_valid


def _read_split_image_ids(root: Path, split: str) -> set[str]:
    import csv

    manifest = root / "data" / "splits" / "ddr" / f"{split}.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if "image_id" not in (reader.fieldnames or []):
            raise ValueError(f"DDR {split} manifest has no image_id column: {manifest}")
        return {row["image_id"] for row in reader}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary_path.replace(path)


def _write_image_shard(
    path: Path,
    image_id: str,
    fold_name: str,
    features: np.ndarray,
    benefits: np.ndarray,
    coordinates: list[tuple[int, int]],
) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            image_id=np.asarray(image_id),
            fold_id=np.asarray(fold_name),
            features=features.astype(np.float32, copy=False),
            benefits=benefits.astype(np.float32, copy=False),
            coordinates=np.asarray(coordinates, dtype=np.int32),
        )
    temporary_path.replace(path)


def _append_image_shard(
    path: Path,
    expected_image_id: str,
    expected_fold_name: str,
    records_features: list[np.ndarray],
    records_benefits: list[np.ndarray],
    records_image_ids: list[str],
    records_coordinates: list[tuple[int, int]],
    records_fold_ids: list[str],
) -> None:
    with np.load(path, allow_pickle=False) as shard:
        image_id = str(shard["image_id"].item())
        fold_name = str(shard["fold_id"].item())
        features = shard["features"]
        benefits = shard["benefits"]
        coordinates = shard["coordinates"]

    if image_id != expected_image_id or fold_name != expected_fold_name:
        raise ValueError(f"Partial target shard does not match its assignment: {path}")
    candidate_count = len(benefits)
    if (
        candidate_count == 0
        or benefits.shape != (candidate_count,)
        or features.shape != (candidate_count, len(FEATURE_NAMES))
        or coordinates.shape != (candidate_count, 2)
        or not np.isfinite(features).all()
        or not np.isfinite(benefits).all()
    ):
        raise ValueError(f"Partial target shard has invalid array shapes: {path}")

    records_features.append(features.astype(np.float32, copy=False))
    records_benefits.append(benefits.astype(np.float32, copy=False))
    records_image_ids.extend([image_id] * candidate_count)
    records_coordinates.extend(
        (int(x), int(y)) for x, y in coordinates.tolist()
    )
    records_fold_ids.extend([fold_name] * candidate_count)


def _load_coarse_checkpoint(path: Path, device: torch.device):
    from src.numpy_checkpoint_compat import ensure_numpy_checkpoint_compat
    ensure_numpy_checkpoint_compat()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint.get("settings")
    if not isinstance(settings, dict) or not isinstance(settings.get("model"), dict):
        raise TypeError(
            f"Unsupported coarse checkpoint format (expected settings.model): {path}"
        )
    model = CoarseUNet(**settings["model"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    image_size = tuple(settings.get("image_size", ()))
    if len(image_size) != 2 or any(int(size) <= 0 for size in image_size):
        raise ValueError(f"Invalid coarse checkpoint image_size: {path}")
    return model, image_size, checkpoint


def _load_patch_checkpoint(path: Path, device: torch.device):
    from src.numpy_checkpoint_compat import ensure_numpy_checkpoint_compat
    ensure_numpy_checkpoint_compat()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise TypeError(
            f"Unsupported Patch U-Net checkpoint format (expected model_config): {path}"
        )
    settings = checkpoint_evaluation_settings(checkpoint)
    if settings["preprocessing"] != "baseline":
        raise ValueError(
            "Selector target generation currently supports baseline "
            "original-resolution Patch U-Net preprocessing only"
        )
    model = PatchUNet(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, settings, checkpoint


@torch.inference_mode()
def _infer_one_image(
    coarse_model: CoarseUNet,
    coarse_sample: dict,
    original_sample: dict,
    patch_model: PatchUNet,
    patch_size: int,
    stride: int,
    patch_batch_size: int,
    device: torch.device,
    lambda_fp: float,
    lesion_threshold: float,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    if coarse_sample["image_id"] != original_sample["image_id"]:
        raise ValueError("Coarse/original dataset image ordering differs")

    coarse_logits = coarse_model(coarse_sample["image"][None].to(device))
    if coarse_logits.shape != (1, 1, *coarse_sample["image"].shape[-2:]):
        raise ValueError("Unexpected coarse checkpoint output shape")
    coarse_probabilities = restore_probability_map(
        torch.sigmoid(coarse_logits.float())[0],
        coarse_sample["metadata"],
    )

    image = original_sample["image"].to(device)
    target = original_sample["mask"]
    coordinates = generate_patch_coordinates(
        tuple(image.shape[-2:]),
        patch_size=patch_size,
        stride=stride,
    )
    if progress_callback is not None:
        progress_callback("features", 0, len(coordinates))
    features = feature_matrix(
        extract_patch_features(
            coarse_probabilities,
            coordinates,
            patch_size=patch_size,
        )
    )
    if progress_callback is not None:
        progress_callback("features", len(coordinates), len(coordinates))

    refined_probabilities = []
    report_every = max(1, (len(coordinates) + 3) // 4)
    next_report = report_every
    for start in range(0, len(coordinates), patch_batch_size):
        batch_coordinates = coordinates[start : start + patch_batch_size]
        patches = torch.stack(
            [
                extract_patch(image, coordinate, patch_size)
                for coordinate in batch_coordinates
            ]
        ).to(device)
        logits = patch_model(patches)
        expected = (len(batch_coordinates), 1, patch_size, patch_size)
        if tuple(logits.shape) != expected:
            raise ValueError("Unexpected Patch U-Net checkpoint output shape")
        refined_probabilities.append(torch.sigmoid(logits.float()).cpu())
        processed = start + len(batch_coordinates)
        if progress_callback is not None and (
            processed >= next_report or processed == len(coordinates)
        ):
            progress_callback("patch inference", processed, len(coordinates))
            next_report = processed + report_every

    patch_predictions = torch.cat(refined_probabilities, dim=0)
    benefits = calculate_patch_benefits_for_patches(
        coarse_probabilities=coarse_probabilities.cpu(),
        refined_probabilities=patch_predictions,
        target=target,
        coordinates=coordinates,
        patch_size=patch_size,
        lambda_fp=lambda_fp,
        threshold=lesion_threshold,
        progress_callback=(
            None
            if progress_callback is None
            else lambda done, total: progress_callback("lesion labels", done, total)
        ),
    )
    return (
        features.cpu(),
        torch.tensor(
            [benefit.benefit for benefit in benefits],
            dtype=torch.float32,
        ),
        coordinates,
    )


def generate_selector_target_dataset(
    root: str | Path,
    fold_manifest_path: str | Path,
    output_path: str | Path,
    device: str | torch.device = "auto",
    patch_batch_size: int = 8,
    lambda_fp: float = 1.0,
    lesion_threshold: float = 0.5,
) -> dict:
    """Generate an NPZ training dataset from DDR train OOF predictions.

    The manifest must assign every target image exactly once and record
    training/selection image IDs for each fold's coarse and patch checkpoints.
    """
    root = Path(root).resolve()
    manifest_path = Path(fold_manifest_path).resolve()
    output = Path(output_path).resolve()
    metadata_path = output.with_suffix(output.suffix + ".json")
    parts_dir = output.with_name(output.name + ".parts")
    if output.exists() and metadata_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing selector targets or metadata: {output}"
        )
    if (output.exists() or metadata_path.exists()) and not parts_dir.is_dir():
        raise FileExistsError(
            "An incomplete selector target output exists without resumable image "
            f"shards: {output}"
        )
    if patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be positive")
    if lambda_fp < 0 or not np.isfinite(lambda_fp):
        raise ValueError("lambda_fp must be finite and nonnegative")
    if not 0 <= lesion_threshold <= 1:
        raise ValueError("lesion_threshold must be between 0 and 1")

    manifest = _load_fold_manifest(manifest_path)
    train_split_path = root / "data" / "splits" / "ddr" / "train.csv"
    valid_split_path = root / "data" / "splits" / "ddr" / "valid.csv"
    train_image_ids = _read_split_image_ids(root, "train")
    valid_image_ids = _read_split_image_ids(root, "valid")
    assigned, selector_train_ids, selector_valid_ids = _validate_fold_manifest(
        manifest,
        train_image_ids,
        train_image_ids | valid_image_ids,
    )

    if str(device) == "auto":
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    original_dataset = RetinalDataset(
        "ddr",
        "train",
        mode="original",
        root=root,
    )
    index_by_id = {
        row["image_id"]: index for index, row in enumerate(original_dataset.samples)
    }
    coarse_datasets: dict[tuple[int, int], RetinalDataset] = {}

    lambda_fp = float(lambda_fp)
    image_order = sorted(assigned)
    fold_names = dict.fromkeys(
        assigned[image_id]["name"] for image_id in image_order
    )
    fold_image_ids_by_name = {
        fold_name: [
            image_id
            for image_id in image_order
            if assigned[image_id]["name"] == fold_name
        ]
        for fold_name in fold_names
    }
    processing_order = [
        image_id
        for fold_name in fold_names
        for image_id in fold_image_ids_by_name[fold_name]
    ]
    folds_by_name = {fold["name"]: fold for fold in manifest["folds"]}
    checkpoint_records = {}
    for fold_name in fold_names:
        fold = folds_by_name[fold_name]
        coarse_path = _resolve_path(fold["coarse_checkpoint"], manifest_path.parent)
        patch_path = _resolve_path(fold["patch_checkpoint"], manifest_path.parent)
        if not coarse_path.is_file() or not patch_path.is_file():
            raise FileNotFoundError(
                f"Missing fold checkpoints: coarse={coarse_path}, patch={patch_path}"
            )
        checkpoint_records[fold_name] = {
            "coarse_checkpoint": str(coarse_path),
            "coarse_sha256": _sha256(coarse_path),
            "patch_checkpoint": str(patch_path),
            "patch_sha256": _sha256(patch_path),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = parts_dir / "state.json"
    shard_paths = {
        image_id: parts_dir / f"{index:06d}.npz"
        for index, image_id in enumerate(image_order)
    }
    run_state = {
        "format": "selector-target-shards-v1",
        "root": str(root),
        "manifest_sha256": _sha256(manifest_path),
        "train_split_sha256": _sha256(train_split_path),
        "valid_split_sha256": _sha256(valid_split_path),
        "checkpoints": checkpoint_records,
        "device": str(target_device),
        "patch_batch_size": patch_batch_size,
        "lambda_fp": lambda_fp,
        "lesion_threshold": lesion_threshold,
    }
    if parts_dir.exists():
        if not state_path.is_file():
            raise RuntimeError(
                f"Partial target directory has no state file: {parts_dir}"
            )
        with state_path.open(encoding="utf-8") as stream:
            saved_state = json.load(stream)
        if saved_state != run_state:
            raise ValueError(
                "Partial target state does not match this run's inputs/settings: "
                f"{parts_dir}"
            )
    else:
        parts_dir.mkdir(parents=True)
        _write_json_atomic(state_path, run_state)

    known_shards = {path.name for path in shard_paths.values()}
    unexpected_shards = {
        path.name
        for path in parts_dir.glob("*.npz")
        if path.name not in known_shards
    }
    if unexpected_shards:
        raise ValueError(
            f"Unexpected partial target shards in {parts_dir}: "
            f"{sorted(unexpected_shards)}"
        )

    records_features: list[np.ndarray] = []
    records_benefits: list[np.ndarray] = []
    records_image_ids: list[str] = []
    records_coordinates: list[tuple[int, int]] = []
    records_fold_ids: list[str] = []
    completed_ids = set()
    for image_id in processing_order:
        shard_path = shard_paths[image_id]
        if shard_path.is_file():
            fold_name = assigned[image_id]["name"]
            _append_image_shard(
                shard_path,
                image_id,
                fold_name,
                records_features,
                records_benefits,
                records_image_ids,
                records_coordinates,
                records_fold_ids,
            )
            completed_ids.add(image_id)

    if (
        (output.exists() or metadata_path.exists())
        and len(completed_ids) != len(image_order)
    ):
        raise RuntimeError(
            "A partial final output exists, but not all image shards are complete; "
            "refusing to overwrite it"
        )

    patch_geometry = None
    progress = tqdm(
        total=len(image_order),
        initial=len(completed_ids),
        desc="Generating OOF selector targets",
        unit="image",
        disable=False,
        mininterval=5.0,
    )
    tqdm.write(
        f"Image shards: {len(completed_ids)}/{len(image_order)} complete; "
        f"using {target_device}"
    )
    try:
        for fold_name in fold_names:
            coarse_path = Path(checkpoint_records[fold_name]["coarse_checkpoint"])
            patch_path = Path(checkpoint_records[fold_name]["patch_checkpoint"])
            coarse_model, image_size, _ = _load_coarse_checkpoint(
                coarse_path,
                target_device,
            )
            patch_model, patch_settings, _ = _load_patch_checkpoint(
                patch_path,
                target_device,
            )
            patch_size = patch_settings["patch_size"]
            stride = patch_settings["stride"]
            current_geometry = (patch_size, stride)
            if patch_geometry is None:
                patch_geometry = current_geometry
            elif current_geometry != patch_geometry:
                raise ValueError(
                    "All OOF folds must use identical Patch U-Net patch size and stride"
                )
            checkpoint_records[fold_name].update(
                {
                    "coarse_image_size": list(image_size),
                    "patch_size": patch_size,
                    "stride": stride,
                }
            )

            fold_image_ids = fold_image_ids_by_name[fold_name]
            if image_size not in coarse_datasets:
                coarse_datasets[image_size] = RetinalDataset(
                    "ddr",
                    "train",
                    mode="coarse",
                    image_size=image_size,
                    root=root,
                    include_original_mask=True,
                )
                coarse_ids = [
                    row["image_id"] for row in coarse_datasets[image_size].samples
                ]
                original_ids = [
                    row["image_id"] for row in original_dataset.samples
                ]
                if coarse_ids != original_ids:
                    raise RuntimeError(
                        "Coarse and original DDR train manifests differ"
                    )

            for image_id in fold_image_ids:
                if image_id in completed_ids:
                    continue
                index = index_by_id[image_id]
                coarse_sample = coarse_datasets[image_size][index]
                original_sample = original_dataset[index]

                def report_image_progress(
                    stage: str,
                    done: int,
                    total: int,
                    current_fold: str = fold_name,
                    current_image: str = image_id,
                ) -> None:
                    progress.set_postfix(
                        fold=current_fold,
                        image=current_image,
                        stage=f"{stage} {done}/{total}",
                    )

                features, benefits, coordinates = _infer_one_image(
                    coarse_model,
                    coarse_sample,
                    original_sample,
                    patch_model,
                    patch_size,
                    stride,
                    patch_batch_size,
                    target_device,
                    lambda_fp,
                    lesion_threshold,
                    progress_callback=report_image_progress,
                )
                feature_values = features.numpy()
                benefit_values = benefits.numpy()
                shard_path = shard_paths[image_id]
                _write_image_shard(
                    shard_path,
                    image_id,
                    fold_name,
                    feature_values,
                    benefit_values,
                    coordinates,
                )
                records_features.append(feature_values)
                records_benefits.append(benefit_values)
                records_image_ids.extend([image_id] * len(coordinates))
                records_coordinates.extend(coordinates)
                records_fold_ids.extend([fold_name] * len(coordinates))
                completed_ids.add(image_id)
                progress.set_postfix(
                    fold=fold_name,
                    image=image_id,
                    stage=f"saved {len(completed_ids)}/{len(image_order)}",
                )
                progress.update()
    finally:
        progress.close()

    train_mask = np.asarray(
        [image_id in selector_train_ids for image_id in records_image_ids], dtype=bool
    )
    valid_mask = np.asarray(
        [image_id in selector_valid_ids for image_id in records_image_ids], dtype=bool
    )

    metadata = {
        "dataset": "ddr",
        "split": "train",
        "target_generation": "out_of_fold",
        "manifest_path": str(manifest_path),
        "manifest_sha256": run_state["manifest_sha256"],
        "image_count": len(set(records_image_ids)),
        "candidate_count": len(records_image_ids),
        "feature_names": list(FEATURE_NAMES),
        "lambda_fp": lambda_fp,
        "lesion_threshold": lesion_threshold,
        "selector_train_images": len(selector_train_ids),
        "selector_valid_images": len(selector_valid_ids),
        "folds": checkpoint_records,
    }
    temporary_output = output.with_name(output.name + ".tmp")
    temporary_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    with temporary_output.open("wb") as stream:
        np.savez_compressed(
            stream,
            features=np.concatenate(records_features).astype(np.float32),
            benefits=np.concatenate(records_benefits).astype(np.float32),
            train=train_mask,
            valid=valid_mask,
            image_ids=np.asarray(records_image_ids, dtype=str),
            coordinates=np.asarray(records_coordinates, dtype=np.int32),
            fold_ids=np.asarray(records_fold_ids, dtype=str),
            feature_names=np.asarray(FEATURE_NAMES, dtype=str),
        )
    _write_json_atomic(temporary_metadata, metadata)
    temporary_output.replace(output)
    temporary_metadata.replace(metadata_path)
    shutil.rmtree(parts_dir)
    return metadata
