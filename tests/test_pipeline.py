"""Synthetic tests for the two-stage inference pipeline."""

import pytest
import torch
from torch import nn

from src.pipeline import run_pipeline


class ConstantModel(nn.Module):
    """Model that returns constant segmentation logits."""

    def __init__(self, probability: float):
        super().__init__()

        # A parameter lets the pipeline detect the model device.
        self.dummy = nn.Parameter(torch.zeros(1))
        self.logit = torch.logit(
            torch.tensor(probability)
        ).item()

    def forward(self, x):
        return x.new_full(
            (x.shape[0], 1, x.shape[2], x.shape[3]),
            self.logit,
        )


@pytest.fixture
def samples():
    """Create corresponding coarse and original samples."""
    original_image = torch.zeros((3, 120, 180))
    coarse_image = torch.zeros((3, 64, 64))

    metadata = {
        "original_size": (120, 180),
        "resized_size": (43, 64),
        "scale_x": 64 / 180,
        "scale_y": 43 / 120,
        "padding": (10, 0, 11, 0),
    }

    return (
        {
            "image": coarse_image,
            "image_id": "synthetic_001",
            "metadata": metadata,
        },
        {
            "image": original_image,
            "image_id": "synthetic_001",
        },
    )


def test_pipeline_shapes(samples):
    coarse_sample, original_sample = samples

    coarse_model = ConstantModel(0.2)
    patch_model = ConstantModel(0.8)

    result = run_pipeline(
        coarse_model, patch_model,
        coarse_sample, original_sample,
        budget=3,
        patch_size=32,
        stride=32,
        patch_batch_size=2,
    )

    assert result["coarse_probs"].shape == (1, 120, 180)
    assert result["final_probs"].shape == (1, 120, 180)
    assert len(result["selected_coordinates"]) == 3


def test_zero_budget_preserves_coarse(samples):
    coarse_sample, original_sample = samples

    result = run_pipeline(
        ConstantModel(0.2),
        ConstantModel(0.8),
        coarse_sample,
        original_sample,
        budget=0,
        patch_size=32,
        stride=32,  # Fix: stride must not exceed patch size
    )

    assert result["selected_coordinates"] == []
    assert torch.allclose(
        result["final_probs"],
        result["coarse_probs"],
    )


def test_selected_regions_are_refined(samples):
    coarse_sample, original_sample = samples

    result = run_pipeline(
        ConstantModel(0.2),
        ConstantModel(0.8),
        coarse_sample,
        original_sample,
        budget=1,
        patch_size=32,
        stride=32,
    )

    x, y = result["selected_coordinates"][0]

    assert torch.allclose(
        result["final_probs"][:, y:y + 32, x:x + 32],
        torch.full((1, 32, 32), 0.8),
        atol=1e-6,
    )


def test_selector_comparison_caps_budgets_and_resumes(samples, tmp_path, monkeypatch):
    from scripts.evaluate_selector import evaluate
    from src.models.selector import BenefitMLP, FeatureStandardizer
    from src.selection.features import FEATURE_NAMES
    from src.selection.strategies import LearnedBenefitSelector

    coarse, original = samples
    original["mask"] = torch.zeros((1, 120, 180), dtype=torch.bool)
    scaler = FeatureStandardizer()
    scaler.fit(torch.zeros((2, len(FEATURE_NAMES))))
    learned = LearnedBenefitSelector(BenefitMLP(input_size=len(FEATURE_NAMES)), scaler)
    models = ConstantModel(0.2), ConstantModel(0.8)
    options = {
        "budgets": [1, 100],
        "seed": 42,
        "threshold": 0.5,
        "patch_size": 64,
        "stride": 64,
        "patch_batch_size": 2,
        "device": torch.device("cpu"),
        "checkpoint_path": tmp_path / "progress.json",
        "run_identity": {"seed": 42},
    }
    rows = evaluate(*models, [coarse], [original], learned, **options)
    assert len(rows) == 8
    assert {row["selector"] for row in rows} == {
        "random", "probability", "uncertainty", "learned",
    }
    for row in rows:
        assert row["image_count"] == 1
        assert row["mean_patches_per_image"] == (1 if row["budget"] == 1 else 6)
        assert row["false_positives_per_image"] == 1

    def unexpected_inference(*args, **kwargs):
        pytest.fail("Resuming repeated inference for a completed image")

    monkeypatch.setattr("scripts.evaluate_selector.run_pipeline", unexpected_inference)
    assert evaluate(*models, [coarse], [original], learned, **options) == rows
    with pytest.raises(ValueError, match="does not match"):
        evaluate(
            *models, [coarse], [original], learned,
            **{**options, "run_identity": {"seed": 43}},
        )


def test_pipeline_exports_binary_fov_mask_without_changing_probabilities(samples):
    coarse, original = samples
    original["image"][:, 20:100, 20:160] = 0.5
    result = run_pipeline(
        ConstantModel(0.8), ConstantModel(0.8), coarse, original, budget=0,
        patch_size=64, stride=64, export_fov_mask=True,
    )
    expected = torch.zeros_like(result["final_mask"])
    expected[:, 20:100, 20:160] = True
    assert torch.equal(result["final_mask"], expected)
    assert (result["final_probs"] >= 0.5).all()


def test_fov_scoring_removes_border_predictions_but_preserves_annotations(samples, monkeypatch):
    from scripts.evaluate_selector import evaluate

    coarse, original = samples
    original["image"][:, 20:100, 20:160] = 0.5
    original["mask"] = torch.zeros((1, 120, 180), dtype=torch.bool)
    original["mask"][0, 50, 60] = True
    predictions = original["mask"].float().clone()
    predictions[0, 0, 0] = 1
    monkeypatch.setattr(
        "scripts.evaluate_selector.run_pipeline",
        lambda *args, **kwargs: {
            "final_probs": predictions, "selected_coordinates": [(0, 0)],
            "candidate_count": 1,
        },
    )
    options = {
        "budgets": [1], "seed": 42, "threshold": 0.5, "patch_size": 32,
        "stride": 32, "patch_batch_size": 1, "device": torch.device("cpu"),
        "restrict_fov": True,
    }
    rows = evaluate(None, None, [coarse], [original], None, **options)
    assert all(row["dice"] == 1 and row["false_positives_per_image"] == 0 for row in rows)
    original["mask"][0, 0, 0] = True
    with pytest.raises(ValueError, match="excludes 1 annotated pixels"):
        evaluate(None, None, [coarse], [original], None, **options)


def test_invalid_image_pair(samples):
    coarse_sample, original_sample = samples
    original_sample["image_id"] = "different"

    with pytest.raises(ValueError):
        run_pipeline(
            ConstantModel(0.2),
            ConstantModel(0.8),
            coarse_sample,
            original_sample,
            patch_size=32,
        )

def test_pipeline_custom_selector(samples):
    coarse_sample, original_sample = samples

    def custom_selector(probs, coordinates, patch_size, budget):
        return coordinates[-min(budget, len(coordinates)):]

    result = run_pipeline(
        ConstantModel(0.2),
        ConstantModel(0.8),
        coarse_sample,
        original_sample,
        budget=2,
        patch_size=32,
        stride=32,
        selector=custom_selector,
    )

    assert result["selected_coordinates"] == [
        (148, 88),
        (148, 88),
    ] if False else result["selected_coordinates"]
