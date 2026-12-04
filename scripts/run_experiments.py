"""Run fair baseline patch-selection experiments with shared model contracts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

if __package__:
    from scripts.run_pipeline import (
        RANDOM_SEED_DERIVATION,
        ROOT,
        SELECTORS,
        _device,
        load_coarse_model,
        load_patch_model,
        pair_samples,
        resolve_pipeline_settings,
        run_inference,
    )
else:  # Supports ``python scripts/run_experiments.py`` as well as module imports.
    from run_pipeline import (
        RANDOM_SEED_DERIVATION,
        ROOT,
        SELECTORS,
        _device,
        load_coarse_model,
        load_patch_model,
        pair_samples,
        resolve_pipeline_settings,
        run_inference,
    )
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import generate_patch_coordinates


@dataclass(frozen=True)
class RunSpec:
    """One selector/budget/seed configuration in a fair experiment."""

    method: str
    selection_strategy: str
    budget: int | None
    seed: int | None


COMPARISON_FIELDS = (
    "status", "method", "selection_strategy", "requested_budget", "seed",
    "dataset", "split", "images_evaluated", "mean_actual_selected_patches",
    "coarse_dice", "refined_dice", "dice_delta",
    "coarse_lesion_sensitivity", "refined_lesion_sensitivity",
    "lesion_sensitivity_delta", "coarse_false_positives_per_image",
    "refined_false_positives_per_image", "false_positives_per_image_reduction",
    "mean_pipeline_inference_seconds_per_image", "pipeline_inference_total_seconds",
    "metric_evaluation_total_seconds", "prediction_disk_writing_total_seconds",
    "run_directory", "error_type", "error_message",
)


def plan_runs(
    strategies: list[str], budgets: list[int], random_seeds: list[int],
    include_exhaustive: bool = False,
) -> list[RunSpec]:
    """Plan a non-duplicated coarse reference and fair selector comparisons."""
    if not strategies or any(strategy not in SELECTORS for strategy in strategies):
        raise ValueError(f"strategies must be drawn from {sorted(SELECTORS)}")
    if not budgets or any(
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 0
        for budget in budgets
    ):
        raise ValueError("budgets must contain non-negative integers")
    if not random_seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in random_seeds
    ):
        raise ValueError("random_seeds must contain at least one integer")
    unique_strategies = list(dict.fromkeys(strategies))
    unique_budgets = list(dict.fromkeys(budgets))
    unique_seeds = list(dict.fromkeys(random_seeds))
    specs = [RunSpec("coarse_only", "probability", 0, None)]
    for budget in unique_budgets:
        if budget == 0:
            continue
        for strategy in unique_strategies:
            if strategy == "random":
                specs.extend(RunSpec("refined", strategy, budget, seed) for seed in unique_seeds)
            else:
                specs.append(RunSpec("refined", strategy, budget, None))
    if include_exhaustive:
        specs.append(RunSpec("exhaustive_refinement", "probability", None, None))
    return specs


def _create_experiment_directory(output_root: str | Path) -> Path:
    root = Path(output_root).expanduser()
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f"experiment_{datetime.now():%Y%m%d_%H%M%S_%f}"
    for suffix in range(1000):
        directory = root / (stem if suffix == 0 else f"{stem}_{suffix}")
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue
    raise RuntimeError("Could not create a unique experiment output directory")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict:
    """Collect Git information when available without requiring Git to run."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            capture_output=True, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            capture_output=True, check=True,
        ).stdout.strip())
        return {"git_revision": revision, "working_tree_dirty": dirty}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"git_revision": None, "working_tree_dirty": None}


def _runtime_provenance(device: torch.device) -> dict:
    """Record runtime details needed to reproduce an experiment environment."""
    metadata = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "cuda_version": torch.version.cuda,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        metadata["gpu_name"] = torch.cuda.get_device_name(device)
    return {**metadata, **_git_provenance()}


def _exhaustive_budget(pairs: list[tuple[dict, dict]], patch_size: int, stride: int) -> int:
    """Return a budget that selects every candidate for every paired image."""
    return max(
        len(generate_patch_coordinates(tuple(original["image"].shape[-2:]), patch_size, stride))
        for _, original in pairs
    )


def _candidate_grid_hashes(
    pairs: list[tuple[dict, dict]], patch_size: int, stride: int,
) -> dict[str, str]:
    """Fingerprint the shared original-coordinate candidate grid per image."""
    hashes = {}
    for _, original in pairs:
        coordinates = generate_patch_coordinates(
            tuple(original["image"].shape[-2:]), patch_size, stride
        )
        payload = json.dumps(coordinates, separators=(",", ":")).encode("utf-8")
        hashes[original["image_id"]] = hashlib.sha256(payload).hexdigest()
    return hashes


def _comparison_row(
    spec: RunSpec, run_directory: Path, dataset: str, split: str,
    experiment_directory: Path,
) -> dict:
    run = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))
    status = json.loads((run_directory / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise RuntimeError(f"Run is not complete: {run_directory}")
    coarse = metrics["coarse_only"]
    refined = metrics["refined"]
    delta = metrics["delta_refined_minus_coarse"]
    images = run["images"]
    return {
        "status": "complete",
        "method": spec.method,
        "selection_strategy": spec.selection_strategy,
        "requested_budget": spec.budget if spec.budget is not None else "all_candidates",
        "seed": spec.seed,
        "dataset": dataset,
        "split": split,
        "images_evaluated": metrics["images_evaluated"],
        "mean_actual_selected_patches": statistics.fmean(
            image["selected_count"] for image in images
        ) if images else 0.0,
        "coarse_dice": coarse["dice"],
        "refined_dice": refined["dice"],
        "dice_delta": delta["dice"],
        "coarse_lesion_sensitivity": coarse["lesion_sensitivity"],
        "refined_lesion_sensitivity": refined["lesion_sensitivity"],
        "lesion_sensitivity_delta": delta["lesion_sensitivity"],
        "coarse_false_positives_per_image": coarse["false_positives_per_image"],
        "refined_false_positives_per_image": refined["false_positives_per_image"],
        "false_positives_per_image_reduction": metrics[
            "false_positives_per_image_reduction"
        ],
        "mean_pipeline_inference_seconds_per_image": metrics["timing_seconds"][
            "pipeline_inference_mean_per_image"
        ],
        "pipeline_inference_total_seconds": metrics["timing_seconds"]["pipeline_inference_total"],
        "metric_evaluation_total_seconds": metrics["timing_seconds"]["metric_evaluation_total"],
        "prediction_disk_writing_total_seconds": metrics["timing_seconds"][
            "prediction_disk_writing_total"
        ],
        "run_directory": str(run_directory.relative_to(experiment_directory)),
        "error_type": "",
        "error_message": "",
    }


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _random_seed_summary(rows: list[dict]) -> list[dict]:
    """Aggregate successful random-selector seed repetitions only."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["status"] != "complete" or row["selection_strategy"] != "random":
            continue
        key = (row["dataset"], row["split"], row["requested_budget"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, members in groups.items():
        summary = {
            "dataset": key[0], "split": key[1], "requested_budget": key[2],
            "successful_seed_runs": len(members),
        }
        for metric in ("refined_dice", "refined_lesion_sensitivity", "refined_false_positives_per_image"):
            values = [float(member[metric]) for member in members]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def run_experiment(
    coarse_model: torch.nn.Module,
    patch_model: torch.nn.Module,
    coarse_dataset,
    original_dataset,
    *,
    dataset: str,
    split: str,
    strategies: list[str],
    budgets: list[int],
    random_seeds: list[int],
    patch_size: int,
    stride: int,
    threshold: float,
    output_root: str | Path,
    max_images: int | None = None,
    save_predictions: bool = False,
    include_exhaustive: bool = False,
    provenance: dict | None = None,
    runner=run_inference,
) -> Path:
    """Execute planned configurations and preserve successful and failed records."""
    started = time.perf_counter()
    specs = plan_runs(strategies, budgets, random_seeds, include_exhaustive)
    pairs = pair_samples(coarse_dataset, original_dataset)
    if max_images is not None:
        pairs = pairs[:max_images]
    if not pairs:
        raise ValueError("experiment requires at least one paired image")
    exhaustive_budget = _exhaustive_budget(pairs, patch_size, stride)
    experiment_directory = _create_experiment_directory(output_root)
    shared = {
        "dataset": dataset,
        "split": split,
        "strategies": list(dict.fromkeys(strategies)),
        "requested_budgets": list(dict.fromkeys(budgets)),
        "random_seeds": list(dict.fromkeys(random_seeds)),
        "random_seed_derivation": RANDOM_SEED_DERIVATION,
        "patch_size": patch_size,
        "stride": stride,
        "threshold": threshold,
        "save_predictions": save_predictions,
        "include_exhaustive": include_exhaustive,
        "exhaustive_budget": exhaustive_budget if include_exhaustive else None,
        "evaluation_image_ids": [original["image_id"] for _, original in pairs],
        "candidate_coordinate_sha256": _candidate_grid_hashes(pairs, patch_size, stride),
        "provenance": provenance or {},
    }
    (experiment_directory / "experiment.json").write_text(
        json.dumps({"shared": shared, "planned_runs": [asdict(spec) for spec in specs]}, indent=2),
        encoding="utf-8",
    )

    rows, failures = [], []
    for index, spec in enumerate(specs):
        budget = exhaustive_budget if spec.method == "exhaustive_refinement" else spec.budget
        if budget is None:
            raise RuntimeError("A non-exhaustive run requires an explicit budget")
        seed = random_seeds[0] if spec.seed is None else spec.seed
        try:
            run_directory = runner(
                coarse_model, patch_model, coarse_dataset, original_dataset,
                selection_strategy=spec.selection_strategy, budget=budget,
                patch_size=patch_size, stride=stride, threshold=threshold,
                seed=seed, output_root=experiment_directory / "runs",
                max_images=max_images, save_predictions=save_predictions,
                provenance={
                    **(provenance or {}),
                    "experiment_method": spec.method,
                    "requested_budget": spec.budget,
                    "effective_budget": budget,
                    "random_seed": spec.seed,
                },
            )
            rows.append(_comparison_row(spec, run_directory, dataset, split, experiment_directory))
        except Exception as exc:  # noqa: BLE001 - a failed configuration must not abort the sweep
            failed_directory = getattr(exc, "output_dir", None)
            relative_directory = (
                str(failed_directory.relative_to(experiment_directory))
                if failed_directory is not None else ""
            )
            failures.append({"spec": asdict(spec), "effective_budget": budget,
                             "run_directory": relative_directory,
                             "error_type": type(exc).__name__, "error_message": str(exc)})
            rows.append({
                "status": "failed", "method": spec.method,
                "selection_strategy": spec.selection_strategy, "requested_budget": spec.budget,
                "seed": spec.seed, "dataset": dataset, "split": split,
                "run_directory": relative_directory,
                "error_type": type(exc).__name__, "error_message": str(exc),
            })

    _write_csv(experiment_directory / "comparison.csv", rows, COMPARISON_FIELDS)
    random_summary = _random_seed_summary(rows)
    summary_fields = (
        "dataset", "split", "requested_budget", "successful_seed_runs",
        "refined_dice_mean", "refined_dice_std", "refined_lesion_sensitivity_mean",
        "refined_lesion_sensitivity_std", "refined_false_positives_per_image_mean",
        "refined_false_positives_per_image_std",
    )
    _write_csv(experiment_directory / "random_seed_summary.csv", random_summary, summary_fields)
    (experiment_directory / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    final_experiment = json.loads((experiment_directory / "experiment.json").read_text(encoding="utf-8"))
    final_experiment["wall_clock_seconds"] = time.perf_counter() - started
    final_experiment["completed_runs"] = sum(row["status"] == "complete" for row in rows)
    final_experiment["failed_runs"] = len(failures)
    (experiment_directory / "experiment.json").write_text(
        json.dumps(final_experiment, indent=2), encoding="utf-8"
    )
    return experiment_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-checkpoint", required=True)
    parser.add_argument("--patch-checkpoint", required=True)
    parser.add_argument("--dataset", choices=("ddr", "idrid"), default="ddr")
    parser.add_argument("--dataset-root", default=str(ROOT))
    parser.add_argument("--split", default="valid")
    parser.add_argument("--strategies", nargs="+", choices=tuple(SELECTORS), default=list(SELECTORS))
    parser.add_argument("--budgets", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--random-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--include-exhaustive", action="store_true")
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--output-dir", default="outputs/experiments")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    if any(budget < 0 for budget in args.budgets):
        parser.error("--budgets must be non-negative")

    device = _device(args.device)
    coarse_model, coarse_checkpoint, coarse_path = load_coarse_model(args.coarse_checkpoint, device)
    patch_model, patch_checkpoint, patch_settings, patch_path = load_patch_model(args.patch_checkpoint, device)
    patch_size, stride, threshold = resolve_pipeline_settings(
        patch_settings, args.patch_size, args.stride, args.threshold
    )
    root = Path(args.dataset_root).expanduser().resolve()
    coarse_dataset = RetinalDataset(
        args.dataset, args.split, mode="coarse",
        image_size=tuple(coarse_checkpoint["settings"]["image_size"]), root=root,
    )
    original_dataset = RetinalDataset(args.dataset, args.split, mode="original", root=root)
    output = run_experiment(
        coarse_model, patch_model, coarse_dataset, original_dataset,
        dataset=args.dataset, split=args.split, strategies=args.strategies,
        budgets=args.budgets, random_seeds=args.random_seeds,
        patch_size=patch_size, stride=stride, threshold=threshold,
        output_root=args.output_dir, max_images=args.max_images,
        save_predictions=args.save_predictions, include_exhaustive=args.include_exhaustive,
        provenance={
            "coarse_checkpoint": str(coarse_path),
            "coarse_checkpoint_sha256": _sha256_file(coarse_path),
            "coarse_epoch": coarse_checkpoint.get("epoch"),
            "patch_checkpoint": str(patch_path),
            "patch_checkpoint_sha256": _sha256_file(patch_path),
            "patch_epoch": patch_checkpoint.get("epoch"),
            "patch_preprocessing": patch_settings["preprocessing"],
            "random_seed_derivation": RANDOM_SEED_DERIVATION,
            **_runtime_provenance(device),
        },
    )
    print(f"Saved experiment results to {output}")


if __name__ == "__main__":
    main()
