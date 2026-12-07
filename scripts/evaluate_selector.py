"""Compare patch selectors on a held-out retinal segmentation split."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from tqdm import tqdm

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import (
    SegmentationMetricsAccumulator,
    SegmentationMetricTarget,
)
from src.evaluation.valid_region_metrics import estimate_retinal_fov
from src.models.selector import load_selector_checkpoint
from src.pipeline import run_pipeline
from src.selection.strategies import (
    LearnedBenefitSelector,
    RankNormalizedHybridSelector,
    select_probability,
    select_random,
    select_uncertainty,
)
from src.training.selector_targets import (
    _load_coarse_checkpoint,
    _load_patch_checkpoint,
    _sha256,
    _write_json_atomic,
)


def evaluate(
    coarse_model,
    patch_model,
    coarse_dataset,
    original_dataset,
    learned,
    *,
    budgets,
    seed,
    threshold,
    patch_size,
    stride,
    patch_batch_size,
    device,
    checkpoint_path=None,
    run_identity=None,
    restrict_fov=False,
    include_hybrid=False,
    progress_every=5,
):
    strategies = {
        "random": select_random,
        "probability": select_probability,
        "uncertainty": select_uncertainty,
        "learned": learned,
    }
    if include_hybrid:
        if learned is None:
            raise ValueError("hybrid requires a learned selector")
        strategies["hybrid"] = RankNormalizedHybridSelector(
            learned.model, learned.scaler, learned.feature_names, mlp_weight=.75
        )
    cases = [(name, budget) for budget in budgets for name in strategies]
    metrics = {case: SegmentationMetricsAccumulator(threshold) for case in cases}
    elapsed = dict.fromkeys(cases, 0.0)
    patches = dict.fromkeys(cases, 0)
    image_count = len(original_dataset)
    if not image_count or len(coarse_dataset) != image_count:
        raise ValueError("Expected nonempty, paired coarse and original datasets")

    completed = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if state["run"] != run_identity:
            raise ValueError("Evaluation checkpoint does not match the current run")
        completed = state["completed_images"]
        if not 0 <= completed <= image_count:
            raise ValueError("Invalid completed image count in evaluation checkpoint")
        for case, record in zip(cases, state["cases"], strict=True):
            elapsed[case] = record["elapsed"]
            patches[case] = record["patches"]
            vars(metrics[case]).update(record["metrics"])

    with tqdm(
        total=image_count,
        initial=completed,
        desc="Evaluating selectors",
        unit="image",
        disable=False,
        mininterval=5,
    ) as progress:
        for index in range(completed, image_count):
            image_start = perf_counter()
            coarse_sample = coarse_dataset[index]
            original_sample = original_dataset[index]
            metric_start = perf_counter()
            target = SegmentationMetricTarget.from_tensor(original_sample["mask"])
            image_id = original_sample["image_id"]
            fov = None
            if restrict_fov:
                fov = estimate_retinal_fov(original_sample["image"])
                if not fov.any().item():
                    raise ValueError(f"{image_id}: retinal field-of-view mask is empty")
                excluded = int((torch.from_numpy(target.mask) & ~fov).sum())
                if excluded:
                    raise ValueError(f"{image_id}: FOV mask excludes {excluded} annotated pixels")
                fov = fov.to(device)
            metric_seconds = perf_counter() - metric_start
            digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
            image_seed = int.from_bytes(digest[:8], "big")
            for case in cases:
                name, budget = case
                progress.set_postfix_str(f"{image_id} {name} K={budget}", refresh=False)
                selector = strategies[name]
                if name == "random":
                    selector = partial(selector, seed=image_seed)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                result = run_pipeline(
                    coarse_model,
                    patch_model,
                    coarse_sample,
                    original_sample,
                    budget=budget,
                    patch_size=patch_size,
                    stride=stride,
                    patch_batch_size=patch_batch_size,
                    selector=selector,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed[case] += perf_counter() - start
                selected_count = len(result["selected_coordinates"])
                if selected_count != min(budget, result["candidate_count"]):
                    raise ValueError(f"{name} did not fill the budget for {image_id}")
                patches[case] += selected_count
                metric_start = perf_counter()
                prediction = result["final_probs"]
                if fov is not None:
                    prediction = (prediction >= threshold) & fov
                metrics[case].update(prediction, target)
                metric_seconds += perf_counter() - metric_start
                del result
            if checkpoint_path is not None:
                _write_json_atomic(
                    checkpoint_path,
                    {
                        "run": run_identity,
                        "completed_images": index + 1,
                        "cases": [
                            {
                                "elapsed": elapsed[key],
                                "patches": patches[key],
                                "metrics": vars(metrics[key]),
                            }
                            for key in cases
                        ],
                    },
                )
            progress.set_postfix_str(
                f"{image_id} wall={perf_counter() - image_start:.1f}s "
                f"metrics={metric_seconds:.1f}s",
                refresh=False,
            )
            progress.update()
            if (index + 1) % progress_every == 0 or index + 1 == image_count:
                wall = perf_counter() - image_start
                print(f"[{index + 1}/{image_count}] image={image_id} | configs={len(cases)} | wall={wall:.1f}s", flush=True)

    return [
        {
            "selector": name,
            "budget": budget,
            "image_count": image_count,
            "mean_patches_per_image": patches[name, budget] / image_count,
            "mean_inference_seconds": elapsed[name, budget] / image_count,
            **metrics[name, budget].compute(),
        }
        for name, budget in cases
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--dataset", choices=("ddr", "idrid"), default="ddr")
    parser.add_argument("--coarse-checkpoint", type=Path, required=True)
    parser.add_argument("--patch-checkpoint", type=Path, required=True)
    parser.add_argument("--selector-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--restrict-fov", action="store_true",
        help="Score predictions only inside the estimated retinal field of view",
    )
    parser.add_argument("--include-hybrid", action="store_true", help="Include frozen hybrid w=.75 for uncached end-to-end timing")
    parser.add_argument("--progress-every", type=int, default=5)
    args = parser.parse_args()
    if min(args.budgets) <= 0 or len(set(args.budgets)) != len(args.budgets):
        parser.error("--budgets must be positive and unique")
    if not 0 <= args.threshold <= 1 or args.patch_batch_size <= 0:
        parser.error(
            "--threshold must be in [0, 1] and --patch-batch-size must be positive"
        )
    if args.progress_every < 1: parser.error("--progress-every must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use a GPU environment or --device cpu")

    coarse, image_size, _ = _load_coarse_checkpoint(args.coarse_checkpoint, device)
    patch, patch_settings, _ = _load_patch_checkpoint(args.patch_checkpoint, device)
    model, scaler, metadata = load_selector_checkpoint(args.selector_checkpoint)
    learned = LearnedBenefitSelector(
        model, scaler, feature_names=metadata["feature_names"]
    )
    original = RetinalDataset(args.dataset, "test", mode="original", root=args.root)
    resized = RetinalDataset(
        args.dataset,
        "test",
        mode="coarse",
        root=args.root,
        image_size=image_size,
    )
    patch_size, stride = patch_settings["patch_size"], patch_settings["stride"]
    settings = {
        "dataset": args.dataset,
        "split": "test",
        "seed": args.seed,
        "threshold": args.threshold,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "coarse_checkpoint": str(args.coarse_checkpoint.resolve()),
        "patch_checkpoint": str(args.patch_checkpoint.resolve()),
        "selector_checkpoint": str(args.selector_checkpoint.resolve()),
        "patch_size": patch_size,
        "stride": stride,
        "patch_batch_size": args.patch_batch_size,
    }
    if args.restrict_fov:
        settings["evaluation_region"] = "retinal_fov_rgb_max_gt_13"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    identity = {
        **settings,
        "version": 1,
        "root": str(args.root.resolve()),
        "budgets": args.budgets,
        "split_sha256": _sha256(
            args.root / "data" / "splits" / args.dataset / "test.csv"
        ),
        "checkpoint_hashes": [
            _sha256(path)
            for path in (
                args.coarse_checkpoint,
                args.patch_checkpoint,
                args.selector_checkpoint,
            )
        ],
    }
    rows = evaluate(
        coarse,
        patch,
        resized,
        original,
        learned,
        budgets=args.budgets,
        seed=args.seed,
        threshold=args.threshold,
        patch_size=patch_size,
        stride=stride,
        patch_batch_size=args.patch_batch_size,
        device=device,
        checkpoint_path=args.output.with_name(args.output.name + ".progress.json"),
        run_identity=identity,
        restrict_fov=args.restrict_fov,
        include_hybrid=args.include_hybrid,
        progress_every=args.progress_every,
    )
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    with temporary_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*settings, *rows[0]])
        writer.writeheader()
        writer.writerows({**settings, **row} for row in rows)
    temporary_output.replace(args.output)
    print(f"Saved {len(rows)} comparison rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
