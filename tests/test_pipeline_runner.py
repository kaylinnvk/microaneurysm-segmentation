"""Focused tests for the executable baseline integration runner."""

import json

import pytest
import torch
from torch import nn

from scripts.run_pipeline import (
    RunFailedError,
    _synchronize,
    _timed_pipeline,
    derive_image_seed,
    load_coarse_model,
    load_patch_model,
    pair_samples,
    resolve_pipeline_settings,
    run_inference,
)
from src.models.coarse_unet import CoarseUNet
from src.models.patch_unet import PatchUNet
from src.selection.strategies import select_random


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
    assert json.loads((output_dir / "status.json").read_text())["status"] == "complete"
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


def test_random_seed_derivation_is_stable_and_budget_prefix_consistent():
    first = derive_image_seed(42, "image-a")
    assert first == derive_image_seed(42, "image-a")
    assert first != derive_image_seed(43, "image-a")
    assert first != derive_image_seed(42, "image-b")
    probabilities = torch.zeros(1, 8, 8)
    coordinates = [(x, y) for y in range(0, 8, 2) for x in range(0, 8, 2)]
    small = select_random(probabilities, coordinates, 2, 3, seed=first)
    large = select_random(probabilities, coordinates, 2, 8, seed=first)
    assert large[:3] == small


def test_cpu_and_mocked_cuda_timing_synchronization(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device))
    _synchronize(torch.device("cpu"))
    assert calls == []
    result, elapsed = _timed_pipeline(torch.device("cuda:0"), lambda: "done")
    assert result == "done"
    assert elapsed >= 0
    assert calls == [torch.device("cuda:0"), torch.device("cuda:0")]


def test_failed_run_writes_status_manifest(monkeypatch, tmp_path):
    coarse, original = _samples()
    import scripts.run_pipeline as runner_module

    def fail_pipeline(*args, **kwargs):
        raise RuntimeError("synthetic inference failure")

    monkeypatch.setattr(runner_module, "run_pipeline", fail_pipeline)
    with pytest.raises(RunFailedError) as failure:
        run_inference(
            ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
            selection_strategy="probability", budget=1, patch_size=16, stride=16,
            threshold=0.5, seed=1, output_root=tmp_path,
        )
    status = json.loads((failure.value.output_dir / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["error_type"] == "RuntimeError"
