"""Focused tests for the executable baseline integration runner."""

import json

import pytest
import torch
from torch import nn

from scripts.run_pipeline import (
    load_coarse_model,
    load_patch_model,
    pair_samples,
    resolve_pipeline_settings,
    run_inference,
)
from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet


class ConstantModel(nn.Module):
    def __init__(self, probability: float):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.logit = torch.logit(torch.tensor(probability)).item()

    def forward(self, inputs):
        return inputs.new_full((inputs.shape[0], 1, *inputs.shape[-2:]), self.logit)


def _samples(image_id="sample"):
    coarse = {
        "image": torch.zeros(3, 64, 64),
        "image_id": image_id,
        "metadata": {
            "original_size": (48, 80), "resized_size": (38, 64),
            "scale_x": 64 / 80, "scale_y": 38 / 48,
            "padding": (13, 0, 13, 0),
        },
    }
    original = {
        "image": torch.zeros(3, 48, 80),
        "mask": torch.zeros(1, 48, 80),
        "image_id": image_id,
    }
    return coarse, original


def _write_checkpoints(tmp_path, preprocessing="baseline"):
    coarse = CoarseUNet(base_channels=8)
    coarse_path = tmp_path / "coarse.pt"
    torch.save({
        "settings": {"model": {"base_channels": 8}, "image_size": [64, 64]},
        "model": coarse.state_dict(), "epoch": 3,
    }, coarse_path)
    patch = PatchUNet(channels=(8, 16))
    patch_path = tmp_path / "patch.pt"
    torch.save({
        "model_config": patch.config,
        "model_state_dict": patch.state_dict(),
        "config": {
            "preprocessing": preprocessing, "patch_size": 16,
            "stride": 8, "threshold": 0.4,
        },
        "epoch": 4,
    }, patch_path)
    return coarse_path, patch_path


def test_checkpoint_loaders_and_saved_geometry_contract(tmp_path):
    coarse_path, patch_path = _write_checkpoints(tmp_path)
    device = torch.device("cpu")
    coarse, _, _ = load_coarse_model(coarse_path, device)
    patch, _, settings, _ = load_patch_model(patch_path, device)

    assert not coarse.training
    assert not patch.training
    assert resolve_pipeline_settings(settings, None, None, None) == (16, 8, 0.4)
    with pytest.raises(ValueError, match="must match"):
        resolve_pipeline_settings(settings, 32, 8, None)


def test_runner_rejects_missing_and_paper_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="Coarse U-Net checkpoint not found"):
        load_coarse_model(tmp_path / "missing.pt", torch.device("cpu"))

    _, paper_path = _write_checkpoints(tmp_path, preprocessing="paper")
    with pytest.raises(ValueError, match="only baseline"):
        load_patch_model(paper_path, torch.device("cpu"))


def test_pair_samples_matches_ids_not_order_and_rejects_mismatch():
    coarse_a, original_a = _samples("a")
    coarse_b, original_b = _samples("b")
    paired = pair_samples([coarse_a, coarse_b], [original_b, original_a])
    assert [(coarse["image_id"], original["image_id"]) for coarse, original in paired] == [
        ("a", "a"), ("b", "b"),
    ]
    with pytest.raises(ValueError, match="image IDs differ"):
        pair_samples([coarse_a], [original_b])


def test_run_inference_saves_maps_masks_and_reproducible_configuration(tmp_path):
    coarse, original = _samples()
    output_dir = run_inference(
        ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
        selection_strategy="probability", budget=1, patch_size=16, stride=16,
        threshold=0.5, seed=9, output_root=tmp_path,
        provenance={"coarse_checkpoint": "coarse.pt"},
    )

    report = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    prediction = torch.load(output_dir / "prediction_0000.pt", weights_only=False)
    assert report["budget"] == 1
    assert report["provenance"]["coarse_checkpoint"] == "coarse.pt"
    assert report["images"][0]["selected_count"] == 1
    assert prediction["final_probs"].shape == (1, 48, 80)
    assert prediction["final_mask"].dtype == torch.bool
    assert prediction["final_mask"].shape == (1, 48, 80)
    assert prediction["final_mask"].any()
    x, y = prediction["selected_coordinates"][0]
    assert 0 <= x <= 64 and 0 <= y <= 32
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["images_evaluated"] == 1
    assert metrics["delta_refined_minus_coarse"]["false_positives_per_image"] > 0
    assert (output_dir / "per_image_metrics.csv").is_file()


def test_run_inference_zero_budget_and_invalid_geometry(tmp_path):
    coarse, original = _samples()
    output_dir = run_inference(
        ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
        selection_strategy="uncertainty", budget=0, patch_size=16, stride=16,
        threshold=0.5, seed=1, output_root=tmp_path,
    )
    prediction = torch.load(output_dir / "prediction_0000.pt", weights_only=False)
    assert prediction["selected_coordinates"] == []
    assert torch.equal(prediction["final_probs"], prediction["coarse_probs"])
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["coarse_only"] == metrics["refined"]
    with pytest.raises(ValueError, match="Original image and mask"):
        invalid = dict(original, mask=torch.zeros(1, 47, 80))
        run_inference(
            ConstantModel(0.2), ConstantModel(0.8), [coarse], [invalid],
            selection_strategy="random", budget=0, patch_size=16, stride=16,
            threshold=0.5, seed=1, output_root=tmp_path,
        )


def test_runner_reports_refinement_improvement_and_can_skip_prediction_tensors(tmp_path):
    coarse, original = _samples()
    original["mask"][:, :16, :16] = 1
    output_dir = run_inference(
        ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
        selection_strategy="probability", budget=1, patch_size=16, stride=16,
        threshold=0.5, seed=1, output_root=tmp_path, save_predictions=False,
    )
    report = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report["save_predictions"] is False
    assert report["images"][0]["prediction_file"] is None
    assert not list(output_dir.glob("prediction_*.pt"))
    assert metrics["delta_refined_minus_coarse"]["dice"] > 0
