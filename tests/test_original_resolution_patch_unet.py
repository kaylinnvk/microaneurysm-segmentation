"""Tests for fair original-resolution Patch U-Net evaluation."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.data_processing.preprocessing import paper_preprocess
from src.evaluation import original_resolution_patch_unet as evaluator
from src.evaluation.full_image import evaluate_full_images
from src.training.checkpoints import checkpoint_evaluation_settings


def _paper_pair():
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    image[30:370, 30:370] = (90, 130, 50)
    mask = np.zeros((400, 400), dtype=np.uint8)
    mask[200:204, 210:214] = 255
    enhanced, transformed, _, metadata = paper_preprocess(
        Image.fromarray(image), Image.fromarray(mask)
    )
    processed = {
        "image_id": "sample",
        "image": torch.from_numpy(np.asarray(enhanced, dtype=np.float32).transpose(2, 0, 1) / 255),
        "mask": torch.from_numpy((np.asarray(transformed) > 0)[None].astype(np.float32)),
        "metadata": metadata,
    }
    original = {
        "image_id": "sample",
        "image": torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255),
        "mask": torch.from_numpy((mask > 0)[None].astype(np.float32)),
    }
    return processed, original


def test_paper_evaluation_restores_probabilities_before_original_mask_metrics(monkeypatch):
    processed, original = _paper_pair()
    calls = []

    def reconstruct(model, image, patch_size, stride, batch_size, device):
        calls.append((tuple(image.shape), patch_size, stride))
        return torch.full((1, *image.shape[-2:]), 0.6)

    monkeypatch.setattr(evaluator, "reconstruct_probability_map", reconstruct)
    report = evaluator.evaluate_original_resolution(
        torch.nn.Identity(), [processed], [original], preprocessing="paper",
        patch_size=256, stride=256, threshold=0.5, batch_size=2, device="cpu",
    )
    assert calls == [((3, 768, 768), 256, 256)]
    assert report["image_ids"] == ["sample"]
    assert report["evaluation_space"] == "original_resolution"
    assert report["sensitivity"] == 1.0


def test_evaluator_rejects_unaligned_processed_and_original_samples(monkeypatch):
    processed, original = _paper_pair()
    original["image_id"] = "other"
    monkeypatch.setattr(evaluator, "reconstruct_probability_map", lambda *args: torch.zeros(1, 768, 768))
    with pytest.raises(ValueError, match="not aligned"):
        evaluator.evaluate_original_resolution(
            torch.nn.Identity(), [processed], [original], preprocessing="paper",
            patch_size=256, stride=256, threshold=0.5, batch_size=1,
        )


def test_checkpoint_evaluation_settings_reads_paper_contract():
    settings = checkpoint_evaluation_settings({"config": {
        "preprocessing": "paper", "patch_size": 256, "stride": 256,
        "threshold": 0.4,
    }})
    assert settings == {"preprocessing": "paper", "patch_size": 256,
                        "stride": 256, "threshold": 0.4}


def test_baseline_original_resolution_evaluation_matches_existing_evaluator():
    class ConstantLogit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, image):
            return image[:, :1] * 0 + 1 + self.anchor * 0

    sample = {"image_id": "baseline", "image": torch.zeros(3, 8, 8),
              "mask": torch.zeros(1, 8, 8)}
    sample["mask"][0, 2:4, 2:4] = 1
    model = ConstantLogit()
    expected = evaluate_full_images(model, [sample], 8, 8, 1, 0.5, "cpu")
    actual = evaluator.evaluate_original_resolution(
        model, [sample], [sample], preprocessing="baseline", patch_size=8,
        stride=8, threshold=0.5, batch_size=1, device="cpu",
    )
    for key in ("dice", "iou", "precision", "sensitivity", "lesion_sensitivity",
                "false_positives_per_image", "empty_image_false_positives", "empty_images"):
        assert actual[key] == expected[key]
