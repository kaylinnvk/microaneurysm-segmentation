"""Patch-model and full-image inference timing utilities."""

import time

import numpy as np
import torch

from src.data_processing.patches import generate_patch_coordinates
from src.inference.patch_inference import (
    predict_patches,
    reconstruct_probability_map,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_inference(model: torch.nn.Module, patches: torch.Tensor,
                        coordinates: list[tuple[int, int]], image: torch.Tensor,
                        patch_size: int = 256, stride: int = 128,
                        batch_size: int = 16, warmup: int = 3,
                        repeats: int = 10,
                        device: str | torch.device | None = None) -> dict:
    """Report model-only latency and complete patch+reconstruction latency."""
    if warmup < 0 or repeats <= 0 or batch_size <= 0 or len(patches) == 0:
        raise ValueError("warmup must be nonnegative; repeats, batch size, and patches must be positive")
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    batch_timings: dict[int, list[float]] = {}
    total_model_seconds = 0.0
    processed_patches = 0
    for _ in range(warmup):
        predict_patches(model, patches, coordinates, batch_size, dev)
    for _ in range(repeats):
        for offset in range(0, len(patches), batch_size):
            batch = patches[offset:offset + batch_size].to(dev)
            _sync(dev)
            start = time.perf_counter()
            with torch.inference_mode():
                model(batch)
            _sync(dev)
            elapsed_ms = (time.perf_counter() - start) * 1000
            actual_batch_size = len(batch)
            batch_timings.setdefault(actual_batch_size, []).append(elapsed_ms)
            total_model_seconds += elapsed_ms / 1000
            processed_patches += actual_batch_size
    pipeline = []
    for _ in range(warmup):
        reconstruct_probability_map(model, image, patch_size, stride, batch_size, dev)
    for _ in range(repeats):
        _sync(dev)
        start = time.perf_counter()
        reconstruct_probability_map(model, image, patch_size, stride, batch_size, dev)
        _sync(dev)
        pipeline.append((time.perf_counter() - start) * 1000)
    full_count = len(generate_patch_coordinates(tuple(image.shape[-2:]), patch_size, stride))

    def latency_summary(values: list[float]) -> dict:
        arr = np.asarray(values)
        return {"mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)), "samples": len(values)}

    batch_latency = {
        size: latency_summary(values) for size, values in sorted(batch_timings.items())
    }
    per_patch_ms = total_model_seconds * 1000 / processed_patches
    model_throughput = processed_patches / total_model_seconds if total_model_seconds else 0.0
    pipeline_seconds = sum(pipeline) / 1000
    return {"model_only_per_patch_latency": {
                "mean_ms": per_patch_ms,
                "patches_per_second": model_throughput,
                "processed_patches": processed_patches,
                "elapsed_ms": total_model_seconds * 1000,
            },
            "model_only_batch_latency_by_size": batch_latency,
            "full_image_pipeline_latency": {
                **latency_summary(pipeline),
                "patches_per_second": len(pipeline) * full_count / pipeline_seconds if pipeline_seconds else 0.0,
                "processed_patches": len(pipeline) * full_count,
                "elapsed_ms": pipeline_seconds * 1000,
            },
            "warmup": warmup, "repeats": repeats,
            "note": "Model-only reports measured forward latency per patch and per batch with transfer excluded; full-image includes extraction, transfer, inference, and merging."}
