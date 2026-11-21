"""Exhaustive full-image validation using GPU-side patch accumulation."""

import torch

from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.inference.patch_inference_optimized import reconstruct_probability_map


@torch.inference_mode()
def evaluate_full_images(
    model: torch.nn.Module,
    dataset,
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 16,
    threshold: float = 0.5,
    device: str | torch.device | None = None,
) -> dict:
    """Evaluate every image and every grid patch with reference metrics."""
    accumulator = SegmentationMetricsAccumulator(threshold)
    image_ids, per_image = [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        probability = reconstruct_probability_map(
            model, sample["image"], patch_size, stride, batch_size, device
        )
        image_ids.append(sample["image_id"])
        per_image.append(accumulator.update(probability, sample["mask"]))
    metrics = accumulator.compute()
    metrics.update({
        "image_ids": image_ids,
        "per_image": per_image,
        "threshold": threshold,
    })
    return metrics
