import pytest
import torch
from torch import nn

from src.evaluation import compare_full_image_implementations as comparison_cli
from src.evaluation.full_image import evaluate_full_images as evaluate_reference
from src.evaluation.full_image_optimized import (
    evaluate_full_images as evaluate_optimized,
)
from src.inference.patch_inference import (
    reconstruct_probability_map as reconstruct_reference,
)
from src.inference.patch_inference_optimized import (
    reconstruct_probability_map as reconstruct_optimized,
)


class InputLogit(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.dropout = nn.Dropout()
        self.dropout.eval()
        self.batch_sizes = []

    def forward(self, images):
        self.batch_sizes.append(len(images))
        return images[:, :1] * 4 - 2 + self.anchor * 0


def test_optimized_probability_map_matches_reference_and_return_patches():
    image = torch.rand(3, 21, 29)
    model = InputLogit()
    model.train()
    model.dropout.eval()
    expected = reconstruct_reference(model, image, 16, 8, 3)
    actual = reconstruct_optimized(model, image, 16, 8, 3)
    detailed = reconstruct_optimized(model, image, 16, 8, 3, return_patches=True)
    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)
    assert torch.allclose(detailed["probability_map"], expected, atol=1e-7, rtol=1e-6)
    assert detailed["patch_probabilities"].shape[0] == len(detailed["coordinates"])
    assert model.training and not model.dropout.training
    assert max(model.batch_sizes) <= 3
    assert torch.equal(actual >= 0.5, expected >= 0.5)


def test_optimized_exhaustive_metrics_match_reference_for_variable_images():
    dataset = [
        {"image": torch.rand(3, 17, 19), "mask": torch.zeros(1, 17, 19), "image_id": "empty"},
        {"image": torch.rand(3, 21, 25), "mask": torch.zeros(1, 21, 25), "image_id": "positive"},
    ]
    dataset[1]["mask"][0, 5:7, 8:10] = 1
    model = InputLogit()
    reference = evaluate_reference(
        model, dataset, patch_size=8, stride=4, batch_size=3, threshold=0.5, device="cpu"
    )
    optimized = evaluate_optimized(
        model, dataset, patch_size=8, stride=4, batch_size=3, threshold=0.5, device="cpu"
    )
    assert optimized["image_ids"] == reference["image_ids"]
    assert optimized["threshold"] == reference["threshold"]
    for key in (
        "dice", "iou", "precision", "sensitivity", "lesion_sensitivity",
        "false_positives_per_image", "empty_image_false_positives", "empty_images",
    ):
        assert optimized[key] == reference[key]
    assert optimized["per_image"] == reference["per_image"]


def test_optimized_inference_restores_mixed_module_states_after_exception():
    class FailingModel(InputLogit):
        def forward(self, images):
            raise RuntimeError("test failure")

    model = FailingModel()
    model.train()
    model.dropout.eval()
    with pytest.raises(RuntimeError, match="test failure"):
        reconstruct_optimized(model, torch.rand(3, 16, 16), 8, 4, 2)
    assert model.training
    assert not model.dropout.training


def test_comparison_cli_creates_report_parent_directory(tmp_path, monkeypatch):
    report_path = tmp_path / "nested" / "reports" / "comparison.json"
    monkeypatch.setattr(
        "sys.argv",
        ["compare", "--checkpoint", "unused.pt", "--output", str(report_path)],
    )
    monkeypatch.setattr(
        comparison_cli,
        "compare_implementations",
        lambda *args, **kwargs: {"image_count": 149},
    )

    comparison_cli.main()

    assert report_path.exists()
    assert '"image_count": 149' in report_path.read_text(encoding="utf-8")
