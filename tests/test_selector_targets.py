import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet
from src.training.selector_targets import (
    _validate_fold_manifest,
    generate_selector_target_dataset,
)


def _fold(image_ids, coarse_train, coarse_select, patch_train, patch_select):
    return {
        "name": "fold-0",
        "image_ids": image_ids,
        "coarse_checkpoint": "coarse.pt",
        "patch_checkpoint": "patch.pt",
        "coarse_training_image_ids": coarse_train,
        "coarse_selection_image_ids": coarse_select,
        "patch_training_image_ids": patch_train,
        "patch_selection_image_ids": patch_select,
    }


def test_oof_manifest_requires_image_disjointness_and_group_roles():
    fold = _fold(
        ["heldout-a", "heldout-b"],
        ["train-1"],
        ["valid-1"],
        ["train-2"],
        [],
    )
    fold["coarse_checkpoint"] = "coarse.pt"
    fold["patch_checkpoint"] = "patch.pt"
    payload = {
        "folds": [fold],
        "selector_train_image_ids": ["heldout-a"],
        "selector_valid_image_ids": ["heldout-b"],
    }

    assigned, train_ids, valid_ids = _validate_fold_manifest(
        payload,
        {"heldout-a", "heldout-b", "train-1", "train-2", "valid-1"},
    )

    assert set(assigned) == {"heldout-a", "heldout-b"}
    assert train_ids == {"heldout-a"}
    assert valid_ids == {"heldout-b"}


def test_oof_manifest_rejects_target_used_for_training_or_selection():
    fold = _fold(
        ["heldout-a"],
        ["heldout-a", "train-1"],
        [],
        ["train-2"],
        [],
    )
    payload = {
        "folds": [fold],
        "selector_train_image_ids": ["heldout-a"],
        "selector_valid_image_ids": ["heldout-b"],
    }

    with pytest.raises(ValueError, match="not out-of-fold"):
        _validate_fold_manifest(
            payload,
            {"heldout-a", "heldout-b", "train-1", "train-2"},
        )


def test_oof_manifest_rejects_duplicate_or_missing_assignment():
    first = _fold(["heldout-a"], ["train-1"], [], ["train-2"], [])
    second = _fold(["heldout-a"], ["train-3"], [], ["train-4"], [])
    second["name"] = "fold-1"
    payload = {
        "folds": [first, second],
        "selector_train_image_ids": ["heldout-a"],
        "selector_valid_image_ids": ["heldout-b"],
    }

    with pytest.raises(ValueError, match="multiple folds"):
        _validate_fold_manifest(
            payload,
            {"heldout-a", "heldout-b", "train-1", "train-2", "train-3", "train-4"},
        )


def test_generate_targets_end_to_end_with_synthetic_data(tmp_path):
    root = tmp_path / "project"
    image_dir = root / "data" / "raw" / "ddr" / "images" / "train"
    mask_dir = root / "data" / "raw" / "ddr" / "masks" / "train" / "microaneurysms"
    split_dir = root / "data" / "splits" / "ddr"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    image_ids = ["heldout-a", "heldout-b", "train-only"]
    with (split_dir / "train.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image_id", "image_path", "mask_path", "has_mask"],
        )
        writer.writeheader()
        for image_id in image_ids:
            image_path = f"data/raw/ddr/images/train/{image_id}.png"
            mask_path = f"data/raw/ddr/masks/train/microaneurysms/{image_id}.png"
            pixels = np.full((64, 64, 3), 100, dtype=np.uint8)
            mask = np.zeros((64, 64), dtype=np.uint8)
            if image_id == "heldout-a":
                mask[8:11, 8:11] = 255
            Image.fromarray(pixels).save(root / image_path)
            Image.fromarray(mask).save(root / mask_path)
            writer.writerow(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "has_mask": True,
                }
            )

    coarse_model = CoarseUNet(base_channels=8)
    coarse_path = tmp_path / "coarse.pt"
    torch.save(
        {
            "settings": {
                "model": {"base_channels": 8},
                "image_size": [64, 64],
            },
            "model": coarse_model.state_dict(),
        },
        coarse_path,
    )

    patch_model = PatchUNet(
        channels=(8, 16),
        norm_groups=8,
    )
    patch_path = tmp_path / "patch.pt"
    torch.save(
        {
            "model_config": patch_model.config,
            "model_state_dict": patch_model.state_dict(),
            "config": {
                "patch_size": 32,
                "stride": 16,
                "threshold": 0.5,
                "preprocessing": "baseline",
            },
        },
        patch_path,
    )

    fold_manifest = root / "oof_folds.json"
    fold_manifest.write_text(
        json.dumps(
            {
                "selector_train_image_ids": ["heldout-a"],
                "selector_valid_image_ids": ["heldout-b"],
                "folds": [
                    {
                        "name": "fold-0",
                        "image_ids": ["heldout-a", "heldout-b"],
                        "coarse_checkpoint": str(coarse_path),
                        "patch_checkpoint": str(patch_path),
                        "coarse_training_image_ids": ["train-only"],
                        "coarse_selection_image_ids": [],
                        "patch_training_image_ids": ["train-only"],
                        "patch_selection_image_ids": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output = root / "outputs" / "selector" / "targets.npz"
    metadata = generate_selector_target_dataset(
        root=root,
        fold_manifest_path=fold_manifest,
        output_path=output,
        device="cpu",
        patch_batch_size=2,
    )

    with np.load(output, allow_pickle=False) as data:
        assert data["features"].shape == (18, 7)
        assert data["benefits"].shape == (18,)
        assert data["train"].sum() == 9
        assert data["valid"].sum() == 9
        assert data["coordinates"].shape == (18, 2)
        assert set(data["image_ids"].tolist()) == {
            "heldout-a",
            "heldout-b",
        }

    assert metadata["target_generation"] == "out_of_fold"
    assert metadata["image_count"] == 2
    assert output.with_suffix(".npz.json").is_file()
