"""Generate development benefit labels using fixed coarse/Patch U-Nets.

This baseline uses DDR validation with fixed, already-trained checkpoints.
It is for integration and development only. It is not strictly out-of-fold
training target generation because DDR validation was also used to select
the Patch U-Net checkpoint. Do not claim it is leakage-free.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import extract_patch, generate_patch_coordinates
from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet
from src.selection.benefits import calculate_patch_benefit
from src.selection.features import FEATURE_NAMES, extract_patch_features, feature_matrix

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def generate_fixed_targets(
    root: Path,
    coarse_checkpoint: Path,
    patch_checkpoint: Path,
    output: Path,
    device: torch.device,
    limit: int | None,
    patch_batch_size: int,
    lambda_fp: float,
    lesion_threshold: float,
) -> dict:
    coarse_payload = torch.load(
        coarse_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    coarse_settings = coarse_payload["settings"]
    coarse_image_size = tuple(coarse_settings["image_size"])
    coarse_model = CoarseUNet(**coarse_settings["model"]).to(device).eval()
    coarse_model.load_state_dict(coarse_payload["model"], strict=True)

    patch_payload = torch.load(
        patch_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    patch_config = patch_payload["model_config"]
    patch_model = PatchUNet(**patch_config).to(device).eval()
    patch_model.load_state_dict(
        patch_payload["model_state_dict"],
        strict=True,
    )
    patch_settings = patch_payload["config"]
    patch_size = int(patch_settings["patch_size"])
    stride = int(patch_settings["stride"])
    threshold = float(patch_settings.get("threshold", 0.5))
    preprocessing = patch_settings.get("preprocessing", "baseline")
    if preprocessing != "baseline":
        raise ValueError(
            "Fixed target generation supports baseline original-resolution "
            "Patch U-Net checkpoints only"
        )

    coarse_dataset = RetinalDataset(
        "ddr",
        "valid",
        mode="coarse",
        image_size=coarse_image_size,
        root=root,
    )
    original_dataset = RetinalDataset(
        "ddr",
        "valid",
        mode="original",
        root=root,
    )
    if len(coarse_dataset) != len(original_dataset):
        raise RuntimeError("Coarse and original DDR validation datasets differ")

    count = len(coarse_dataset) if limit is None else min(limit, len(coarse_dataset))
    if count < 1:
        raise ValueError("At least one image is required")
    if not 0 <= lesion_threshold <= 1:
        raise ValueError("lesion_threshold must be between 0 and 1")
    if lambda_fp < 0:
        raise ValueError("lambda_fp must be nonnegative")
    if patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be positive")

    feature_rows = []
    benefit_rows = []
    image_ids = []
    coordinates = []

    for index in range(count):
        coarse_sample = coarse_dataset[index]
        original_sample = original_dataset[index]
        if coarse_sample["image_id"] != original_sample["image_id"]:
            raise RuntimeError("DDR coarse/original image ordering differs")

        coarse_logits = coarse_model(coarse_sample["image"][None].to(device))
        coarse_probs = restore_probability_map(
            torch.sigmoid(coarse_logits.float())[0].cpu(),
            coarse_sample["metadata"],
        )
        original_image = original_sample["image"]
        target = original_sample["mask"]
        candidate_coordinates = generate_patch_coordinates(
            tuple(original_image.shape[-2:]),
            patch_size=patch_size,
            stride=stride,
        )

        records = extract_patch_features(
            coarse_probs,
            candidate_coordinates,
            patch_size=patch_size,
            threshold=threshold,
        )
        feature_rows.append(feature_matrix(records).numpy())

        patch_probabilities = []
        for start in range(0, len(candidate_coordinates), patch_batch_size):
            batch_coordinates = candidate_coordinates[start : start + patch_batch_size]
            batch = torch.stack(
                [
                    extract_patch(original_image, coordinate, patch_size)
                    for coordinate in batch_coordinates
                ]
            ).to(device)
            logits = patch_model(batch)
            expected = (
                len(batch_coordinates),
                1,
                patch_size,
                patch_size,
            )
            if tuple(logits.shape) != expected:
                raise RuntimeError(
                    f"Unexpected Patch U-Net output shape: {tuple(logits.shape)}"
                )
            patch_probabilities.append(torch.sigmoid(logits.float()).cpu())

        refined = torch.cat(patch_probabilities, dim=0)
        image_benefits = []
        for prediction, (x, y) in zip(refined, candidate_coordinates):
            region = (
                slice(y, y + patch_size),
                slice(x, x + patch_size),
            )
            result = calculate_patch_benefit(
                coordinate=(x, y),
                coarse_probabilities=coarse_probs[:, region[0], region[1]],
                refined_probabilities=prediction,
                target=target[:, region[0], region[1]],
                lambda_fp=lambda_fp,
                threshold=lesion_threshold,
            )
            image_benefits.append(result.benefit)

        benefit_rows.append(np.asarray(image_benefits, dtype=np.float32))
        image_ids.extend([coarse_sample["image_id"]] * len(candidate_coordinates))
        coordinates.extend(candidate_coordinates)

    features = np.concatenate(feature_rows).astype(np.float32)
    benefits = np.concatenate(benefit_rows).astype(np.float32)

    sorted_ids = sorted(set(image_ids))
    train_count = max(1, round(len(sorted_ids) * 0.8))
    train_ids = set(sorted_ids[:train_count])
    valid_ids = set(sorted_ids[train_count:])
    if not valid_ids:
        train_ids = set(sorted_ids[:-1])
        valid_ids = set(sorted_ids[-1:])

    train = np.asarray([image_id in train_ids for image_id in image_ids], dtype=bool)
    valid = np.asarray([image_id in valid_ids for image_id in image_ids], dtype=bool)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output}")

    np.savez_compressed(
        output,
        features=features,
        benefits=benefits,
        train=train,
        valid=valid,
        image_ids=np.asarray(image_ids, dtype=str),
        coordinates=np.asarray(coordinates, dtype=np.int32),
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
    )

    metadata = {
        "status": "development_fixed_checkpoint",
        "dataset": "ddr",
        "split": "valid",
        "out_of_fold": False,
        "leakage_note": (
            "The fixed checkpoints are already trained/selected using DDR "
            "development data; this output is not a strict OOF experiment."
        ),
        "coarse_checkpoint": str(coarse_checkpoint),
        "coarse_checkpoint_sha256": sha256(coarse_checkpoint),
        "patch_checkpoint": str(patch_checkpoint),
        "patch_checkpoint_sha256": sha256(patch_checkpoint),
        "device": str(device),
        "image_count": len(set(image_ids)),
        "candidate_count": len(image_ids),
        "selector_train_images": len(train_ids),
        "selector_valid_images": len(valid_ids),
        "patch_size": patch_size,
        "stride": stride,
        "lambda_fp": lambda_fp,
        "lesion_threshold": lesion_threshold,
        "feature_names": list(FEATURE_NAMES),
    }
    metadata_path = output.with_suffix(output.suffix + ".json")
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate fixed-checkpoint DDR validation selector labels"
    )
    parser.add_argument(
        "--coarse-checkpoint",
        default=str(ROOT / "checkpoints" / "coarse_unet" / "best_dice.pt"),
    )
    parser.add_argument(
        "--patch-checkpoint",
        default=str(ROOT / "checkpoints" / "patch_unet" / "best.pt"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "outputs" / "selector" / "fixed_valid.npz"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--lambda-fp", type=float, default=1.0)
    parser.add_argument("--lesion-threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.patch_batch_size <= 0:
        parser.error("--patch-batch-size must be positive")
    if args.lambda_fp < 0:
        parser.error("--lambda-fp must be nonnegative")
    if not 0 <= args.lesion_threshold <= 1:
        parser.error("--lesion-threshold must be between 0 and 1")

    target_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if target_device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    metadata = generate_fixed_targets(
        root=ROOT,
        coarse_checkpoint=Path(args.coarse_checkpoint),
        patch_checkpoint=Path(args.patch_checkpoint),
        output=Path(args.output),
        device=target_device,
        limit=args.limit,
        patch_batch_size=args.patch_batch_size,
        lambda_fp=args.lambda_fp,
        lesion_threshold=args.lesion_threshold,
    )
    print(
        f"Saved {metadata['candidate_count']} development candidates from "
        f"{metadata['image_count']} DDR validation images"
    )
    print("Status:", metadata["status"])
    print("Output:", args.output)


if __name__ == "__main__":
    main()
