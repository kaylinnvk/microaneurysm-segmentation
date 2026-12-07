"""Create resumable, original-resolution frozen-baseline prediction caches.

This portable entry point intentionally performs inference only. It never
touches OOF caches/checkpoints and writes one independently validated record
per image, making interrupted GPU-cluster jobs safe to resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from PIL import Image

# This file is designed to be invoked as ``python scripts/<file>.py``; sibling
# imports therefore use the script directory rather than assuming scripts is a
# Python package.
from run_pipeline import (
    load_coarse_model,
    load_patch_model,
    resolve_pipeline_settings,
)

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.diagnostics.cached_analysis import (
    PredictionCache,
    checkpoint_sha256,
    weighted_reconstruct,
)
from src.inference.patch_inference import reconstruct_probability_map


def device_for(value: str) -> torch.device:
    if value == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available(): raise ValueError("CUDA requested but unavailable")
    return result


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_indices(coarse_dataset: RetinalDataset, original_dataset: RetinalDataset) -> list[tuple[int, int]]:
    """Pair manifest indices without materializing images in RAM."""
    coarse_ids = [sample["image_id"] for sample in coarse_dataset.samples]
    original_by_id = {sample["image_id"]: index for index, sample in enumerate(original_dataset.samples)}
    if len(original_by_id) != len(original_dataset.samples) or set(coarse_ids) != set(original_by_id):
        raise ValueError("coarse and original DDR manifests must contain identical unique image IDs")
    return [(index, original_by_id[image_id]) for index, image_id in enumerate(coarse_ids)]


def estimate_cache_bytes(original_dataset: RetinalDataset, pairs: list[tuple[int, int]], patch_size: int, stride: int) -> int:
    """Conservative uncompressed FP32 payload estimate, including native patches."""
    total = 0
    for _, original_index in pairs:
        sample = original_dataset.samples[original_index]
        with Image.open(original_dataset.root / sample["image_path"]) as image:
            width, height = image.size
        columns = 1 + max(0, (width - patch_size + stride - 1) // stride)
        rows = 1 + max(0, (height - patch_size + stride - 1) // stride)
        # Four full-resolution FP32 arrays plus all individual patch probabilities.
        total += 16 * height * width + 4 * rows * columns * patch_size * patch_size
    return total


def available_bytes(path: Path) -> int:
    candidate = path.resolve()
    while not candidate.exists(): candidate = candidate.parent
    return shutil.disk_usage(candidate).free


def cache_metadata(args, coarse_path: Path, patch_path: Path, coarse_checkpoint: dict,
                   patch_checkpoint: dict, patch_settings: dict, patch_size: int,
                   stride: int, manifest: Path) -> dict:
    payload = {
        "dataset": args.dataset, "split": args.split,
        "manifest_sha256": _sha256_bytes(manifest),
        "coarse_checkpoint_name": coarse_path.name,
        "coarse_sha256": checkpoint_sha256(coarse_path),
        "coarse_epoch": coarse_checkpoint.get("epoch"),
        "coarse_model_config": coarse_checkpoint["settings"]["model"],
        "coarse_image_size": list(coarse_checkpoint["settings"]["image_size"]),
        "patch_checkpoint_name": patch_path.name,
        "patch_sha256": checkpoint_sha256(patch_path),
        "patch_epoch": patch_checkpoint.get("epoch"),
        "patch_model_config": patch_checkpoint["model_config"],
        "patch_preprocessing": patch_settings["preprocessing"],
        "patch_threshold": patch_settings["threshold"],
        "threshold_rule": "probability >= threshold",
        "patch_size": patch_size, "stride": stride, "precision": "fp32",
        "format": "original-resolution-v1",
    }
    # Preserve exact equality with JSON decoded from run.json on a resumed run.
    return json.loads(json.dumps(payload, sort_keys=True))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-checkpoint", required=True); parser.add_argument("--patch-checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="ddr", choices=("ddr", "idrid")); parser.add_argument("--split", default="valid")
    parser.add_argument("--device", default="auto"); parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--max-images", type=int); parser.add_argument("--patch-size", type=int); parser.add_argument("--stride", type=int)
    parser.add_argument("--expected-coarse-epoch", type=int)
    parser.add_argument("--expected-patch-epoch", type=int)
    parser.add_argument("--min-free-gib", type=float, default=0.0)
    parser.add_argument("--estimate-only", action="store_true", help="Validate setup and report required cache storage without inference")
    parser.add_argument("--progress-every", type=int, default=5)
    args = parser.parse_args()
    if (args.patch_batch_size < 1 or args.progress_every < 1 or args.max_images is not None and args.max_images < 1
            or args.min_free_gib < 0):
        parser.error("batch size/max images must be positive and --min-free-gib non-negative")
    device = device_for(args.device)
    coarse, coarse_ckpt, coarse_path = load_coarse_model(args.coarse_checkpoint, device)
    patch, patch_ckpt, patch_settings, patch_path = load_patch_model(args.patch_checkpoint, device)
    if args.expected_coarse_epoch is not None and coarse_ckpt.get("epoch") != args.expected_coarse_epoch:
        raise ValueError(f"coarse checkpoint epoch is {coarse_ckpt.get('epoch')!r}, expected {args.expected_coarse_epoch}")
    if args.expected_patch_epoch is not None and patch_ckpt.get("epoch") != args.expected_patch_epoch:
        raise ValueError(f"patch checkpoint epoch is {patch_ckpt.get('epoch')!r}, expected {args.expected_patch_epoch}")
    patch_size, stride, _ = resolve_pipeline_settings(patch_settings, args.patch_size, args.stride, None)
    if patch_settings["preprocessing"] != "baseline": raise ValueError("original-resolution cache inference requires baseline Patch U-Net preprocessing")
    root = Path(args.dataset_root).resolve()
    if not root.is_dir(): raise FileNotFoundError(f"dataset root not found: {root}")
    coarse_ds = RetinalDataset(args.dataset, args.split, mode="coarse", image_size=tuple(coarse_ckpt["settings"]["image_size"]), root=root)
    original_ds = RetinalDataset(args.dataset, args.split, mode="original", root=root)
    pairs = paired_indices(coarse_ds, original_ds)[:args.max_images]
    manifest = root / "data" / "splits" / args.dataset / f"{args.split}.csv"
    metadata = cache_metadata(args, coarse_path, patch_path, coarse_ckpt, patch_ckpt, patch_settings, patch_size, stride, manifest)
    cache = PredictionCache(args.output_dir, metadata)
    estimated_bytes = estimate_cache_bytes(original_ds, pairs, patch_size, stride)
    free_bytes = available_bytes(Path(args.output_dir))
    required_bytes = max(estimated_bytes, int(args.min_free_gib * 2**30))
    print(f"Estimated cache payload: {estimated_bytes / 2**30:.2f} GiB; available: {free_bytes / 2**30:.2f} GiB.")
    if free_bytes < required_bytes:
        raise OSError("insufficient free disk space for cache estimate; choose another output directory or free space")
    if args.estimate_only:
        print(f"Cache plan validated: images={len(pairs)}, patch_size={patch_size}, stride={stride}, device={device}.")
        return
    cache.initialize()
    started=time.perf_counter(); written_bytes=sum(p.stat().st_size for p in cache.root.glob('*.pt'))
    print(f"Starting cache: dataset={args.dataset} split={args.split} images={len(pairs)} device={device} output={cache.root} | coarse={coarse_path.name} {checkpoint_sha256(coarse_path)} | patch={patch_path.name} {checkpoint_sha256(patch_path)}",flush=True)
    for index, (coarse_index, original_index) in enumerate(pairs, 1):
        coarse_sample, original_sample = coarse_ds[coarse_index], original_ds[original_index]
        image_id = original_sample["image_id"]
        if cache.complete(image_id):
            status='cache hit'
        else:
            started_image = time.perf_counter()
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            logits = coarse(coarse_sample["image"].unsqueeze(0).to(device))
            coarse_probs = restore_probability_map(torch.sigmoid(logits)[0], coarse_sample["metadata"]).float().cpu()
            exhaustive = reconstruct_probability_map(patch, original_sample["image"], patch_size, stride, args.patch_batch_size, device, return_patches=True)
            individual = exhaustive["patch_probabilities"].float().cpu()
            reconstructed, coverage = weighted_reconstruct(coarse_probs, individual, exhaustive["coordinates"], patch_size)
            elapsed = time.perf_counter() - started_image
            cache.save(image_id, {"coarse_probs": coarse_probs, "patch_probs": reconstructed, "target": original_sample["mask"],
                                  "coordinates": exhaustive["coordinates"], "candidate_coordinates": exhaustive["coordinates"],
                                  "individual_patch_probs": individual, "coverage": coverage.float(),
                                  "runtime_seconds": elapsed, "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
            written_bytes+=(cache._path(image_id).stat().st_size);status=f'cached in {elapsed:.1f}s'
        if index%args.progress_every==0 or index==len(pairs):
            elapsed=time.perf_counter()-started;avg=elapsed/index;eta=avg*(len(pairs)-index);gpu=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0
            print(f"[{index}/{len(pairs)}] {100*index/len(pairs):.1f}% | image={image_id} | patches={len(original_sample['image']) if False else len(cache.load(image_id)['coordinates'])} | {status} | elapsed={elapsed:.1f}s | avg={avg:.2f}s/image | ETA={eta:.0f}s | cache_written={written_bytes/2**30:.2f} GiB | GPU_peak={gpu:.2f} GiB",flush=True)
    print(f"Completed cache: images={len(pairs)} runtime={time.perf_counter()-started:.1f}s output={cache.root}",flush=True)


if __name__ == "__main__": main()
