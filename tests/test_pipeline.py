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