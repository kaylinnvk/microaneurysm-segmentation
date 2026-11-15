"""Benchmark PatchDataset input throughput without running model training."""

import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from src.data_processing.datasets import PatchDataset


def benchmark_loader(
    dataset,
    worker_counts: list[int],
    batch_size: int = 8,
    repeats: int = 3,
    device: str = "auto",
) -> list[dict]:
    if batch_size <= 0 or repeats <= 0 or any(count < 0 for count in worker_counts):
        raise ValueError("batch_size/repeats must be positive and worker counts nonnegative")
    target_device = torch.device(
        device if device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    )
    pin_memory = target_device.type == "cuda"
    results = []
    for workers in worker_counts:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=False,
            **({"prefetch_factor": 2} if workers else {}),
        )
        pass_seconds = []
        first_batch_seconds = []
        processed = 0
        for _ in range(repeats):
            started = time.perf_counter()
            first_batch = True
            for batch in loader:
                images = batch["image"].to(target_device, non_blocking=pin_memory)
                masks = batch["mask"].to(target_device, non_blocking=pin_memory)
                if first_batch:
                    first_batch_seconds.append(time.perf_counter() - started)
                    first_batch = False
                processed += len(images)
                del images, masks
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            pass_seconds.append(time.perf_counter() - started)
        elapsed = sum(pass_seconds)
        results.append({
            "workers": workers,
            "pin_memory": pin_memory,
            "samples_per_pass": len(dataset),
            "repeats": repeats,
            "mean_first_batch_seconds": sum(first_batch_seconds) / repeats,
            "mean_pass_seconds": elapsed / repeats,
            "patches_per_second": processed / elapsed if elapsed else 0.0,
            "pass_seconds": pass_seconds,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-counts", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--patch-cache", action="store_true")
    args = parser.parse_args()
    dataset = PatchDataset(
        dataset="ddr", split="train", sampling="balanced",
        patch_size=256, stride=128, patches_per_image=32,
        positive_fraction=0.5, seed=42, cache=True,
        patch_cache=args.patch_cache,
    )
    print(json.dumps(benchmark_loader(
        dataset, args.worker_counts, args.batch_size, args.repeats, args.device
    ), indent=2))


if __name__ == "__main__":
    main()
