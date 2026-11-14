"""Exhaustive original-resolution validation for the Patch U-Net."""

import torch

from src.evaluation.metrics import segmentation_metrics, segmentation_metrics_variable
from src.inference.patch_inference import reconstruct_probability_map


@torch.inference_mode()
def evaluate_full_images(model: torch.nn.Module, dataset,
                         patch_size: int = 256, stride: int = 128,
                         batch_size: int = 16, threshold: float = 0.5,
                         device: str | torch.device | None = None) -> dict:
    """Evaluate every dataset image using exhaustive patches and shared merging."""
    predictions, targets, image_ids, per_image = [], [], [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        probability = reconstruct_probability_map(
            model, sample["image"], patch_size, stride, batch_size, device
        )
        truth = sample["mask"].cpu()
        predictions.append(probability.cpu())
        targets.append(truth)
        image_ids.append(sample["image_id"])
        per_image.append(segmentation_metrics(probability[None], truth[None], threshold))
    metrics = segmentation_metrics_variable(predictions, targets, threshold)
    metrics.update({"image_ids": image_ids, "per_image": per_image,
                    "threshold": threshold})
    return metrics
