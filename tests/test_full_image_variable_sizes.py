import torch
from torch import nn

from src.evaluation.full_image import evaluate_full_images


class ChannelThreshold(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, image):
        return image[:, :1] * 20 - 10 + self.anchor * 0


def test_full_image_metrics_support_different_sizes_and_empty_masks():
    positive_mask = torch.zeros(1, 12, 15)
    positive_mask[0, 5, 7] = 1
    dataset = [
        {"image": torch.ones(3, 12, 15), "mask": positive_mask, "image_id": "positive",
         "valid_mask": torch.zeros(1, 12, 15)},
        {"image": torch.zeros(3, 13, 17), "mask": torch.zeros(1, 13, 17), "image_id": "empty",
         "valid_mask": torch.zeros(1, 13, 17)},
    ]
    metrics = evaluate_full_images(
        ChannelThreshold(), dataset, patch_size=8, stride=4, batch_size=2, threshold=0.5
    )
    assert metrics["dice"] == 2 / 181
    assert metrics["iou"] == 1 / 180
    assert metrics["precision"] == 1 / 180
    assert metrics["sensitivity"] == 1
    assert metrics["lesion_sensitivity"] == 1
    assert metrics["false_positives_per_image"] == 0
    assert metrics["empty_image_false_positives"] == 0
    assert metrics["empty_images"] == 1
    assert metrics["image_ids"] == ["positive", "empty"]
