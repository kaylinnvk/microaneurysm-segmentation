"""Resumable CPU-only comparison of deployable cached patch selectors.

The selector sees only cached coarse probabilities and the candidate grid.
Cached Patch U-Net outputs are indexed only after selection, for merging and
evaluation.  This deliberately keeps the experiment comparable to inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics.cached_analysis import _as_2d, PredictionCache, checkpoint_sha256, fuse_probabilities, weighted_reconstruct
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.models.selector import load_selector_checkpoint
from src.selection.benefits import calculate_patch_benefits_for_patches
from src.selection.strategies import LearnedBenefitSelector, RankNormalizedHybridSelector, select_probability, select_random, select_uncertainty

# Bump when result semantics/provenance validation change; old partial outputs
# must not be resumed with a different cache-shape handling implementation.
VERSION = 3
SELECTORS = {"probability": select_probability, "uncertainty": select_uncertainty}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def image_seed(experiment_seed: int, image_id: str) -> int:
    """The stable image-specific random seed used by ``run_pipeline.py``."""
    return int.from_bytes(hashlib.sha256(f"{experiment_seed}\0{image_id}".encode()).digest()[:8], "big")


def configuration(args: argparse.Namespace, metadata: dict, ids: list[str]) -> dict:
    return {"version": VERSION, "cache_metadata": metadata, "selector_definitions": {
        "random": "random.Random(sha256(seed + NUL + image_id)[:8]).shuffle; prefix",
        "probability": "descending maximum coarse probability in patch; stable input-order ties",
        "uncertainty": "descending mean binary entropy of coarse probabilities; stable input-order ties",
        "learned": "production LearnedBenefitSelector; coarse features only; stable input-order ties",
        "hybrid": "rank-normalized learned benefit and mean binary entropy; production endpoints and stable ties",
        "original-benefit-oracle": "NON-DEPLOYABLE standalone lesion-benefit target; GT and individual patch predictions",
    }, "patch_size": args.patch_size, "threshold": args.threshold, "overlap_weight": args.overlap_weight,
            "fusion_alphas": args.fusion_alphas, "budgets": args.budgets, "selectors": args.selectors, "hybrid_mlp_weight": args.hybrid_mlp_weight,
            "random_seeds": args.random_seeds, "image_ids": ids,
            "selector_checkpoint": None if args.learned is None else {
                "path": str(args.selector_checkpoint.resolve()), "sha256": checkpoint_sha256(args.selector_checkpoint),
                "feature_names": list(args.learned.feature_names), "model_config": {
                    **args.learned.model.config,
                    "hidden_sizes": list(args.learned.model.config["hidden_sizes"]),
                },
            }, "benefit_oracle": {"lambda_fp": args.benefit_lambda_fp, "threshold": args.benefit_threshold}}


def logger_for(output: Path) -> logging.Logger:
    log = logging.getLogger("cached_selector_comparison")
    log.handlers.clear(); log.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output / "analysis.log", encoding="utf-8")):
        handler.setFormatter(formatter); log.addHandler(handler)
    return log


def rss_gib() -> float | None:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    except (ImportError, AttributeError):
        return None


def binary_mask_2d(value: torch.Tensor, name: str, threshold: float | None = None) -> np.ndarray:
    """Use the cache's canonical [H,W]/[1,H,W] conversion before OpenCV."""
    try:
        array = _as_2d(value).numpy()
    except ValueError as error:
        raise ValueError(f"{name} must have shape [H,W] or [1,H,W]") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    mask = array > 0 if threshold is None else array >= threshold
    result = np.ascontiguousarray(mask, dtype=np.uint8)
    if result.ndim != 2 or result.dtype != np.uint8 or not result.flags.c_contiguous:
        raise ValueError(f"{name} mask must be a C-contiguous 2-D uint8 array; got shape={result.shape}, dtype={result.dtype}")
    return result


def coverage_metrics(target: torch.Tensor, coarse: torch.Tensor, coordinates: list[tuple[int, int]], patch_size: int, threshold: float) -> dict:
    """GT-only diagnostics; never called until after selector ranking."""
    truth = binary_mask_2d(target, "target")
    coarse_pred = binary_mask_2d(coarse, "coarse_probs", threshold)
    if truth.shape != coarse_pred.shape:
        raise ValueError(f"target and coarse_probs geometry differs: {truth.shape} != {coarse_pred.shape}")
    covered = np.zeros(truth.shape, dtype=np.uint8, order="C")
    height, width = truth.shape
    for x, y in coordinates:
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
            raise ValueError(f"selected coordinate {(x, y)} with patch_size={patch_size} is outside image shape={truth.shape}")
        covered[y:y + patch_size, x:x + patch_size] = True
    if covered.ndim != 2 or covered.dtype != np.uint8 or not covered.flags.c_contiguous:
        raise ValueError("selected-region mask must be a C-contiguous 2-D uint8 array")
    _, labels = cv2.connectedComponents(truth, connectivity=8)
    lesion_count = int(labels.max())
    hit = lambda label, mask: bool(np.any((labels == label) & (mask != 0)))
    lesion_hits = sum(hit(label, covered) for label in range(1, lesion_count + 1))
    missed = [label for label in range(1, lesion_count + 1) if not hit(label, coarse_pred)]
    missed_hits = sum(hit(label, covered) for label in missed)
    unique = int(covered.sum()); selected_area = len(coordinates) * patch_size * patch_size
    return {
        "positive_pixel_coverage": float(((covered != 0) & (truth != 0)).sum() / truth.sum()) if truth.any() else 1.0,
        "lesion_coverage": lesion_hits / lesion_count if lesion_count else 1.0,
        "missed_lesion_coverage": missed_hits / len(missed) if missed else 1.0,
        "retinal_area_coverage": float(covered.mean()),
        "covered_positive_pixels": int(((covered != 0) & (truth != 0)).sum()), "positive_pixels": int(truth.sum()),
        "covered_lesions": lesion_hits, "lesions": lesion_count,
        "covered_missed_lesions": missed_hits, "missed_lesions": len(missed),
        "covered_pixels": unique, "pixels": int(covered.size), "selected_patch_area": selected_area,
        "overlap_pixels": selected_area - unique,
    }


def rankings(record: dict, args: argparse.Namespace, image_id: str) -> dict[tuple[str, int | None], list[tuple[int, int]]]:
    """Produce one full ordering per selector; budgets use nested prefixes."""
    candidates = [tuple(c) for c in record["candidate_coordinates"]]
    coarse = torch.as_tensor(record["coarse_probs"])
    # PredictionCache accepts either [H,W] or [1,H,W], whereas the production
    # selector contract deliberately requires the latter.
    if coarse.ndim == 2:
        coarse = coarse.unsqueeze(0)
    maximum = len(candidates)
    result = {}
    for name in args.selectors:
        if name == "random":
            for seed in args.random_seeds:
                result[(name, seed)] = select_random(coarse, candidates, args.patch_size, maximum, image_seed(seed, image_id))
        elif name == "learned":
            if args.learned is None:
                raise ValueError("--selector-checkpoint is required for learned selection")
            result[(name, None)] = args.learned(coarse, candidates, args.patch_size, maximum)
        elif name == "hybrid":
            if args.hybrid is None: raise ValueError("--selector-checkpoint is required for hybrid selection")
            result[(name, None)] = args.hybrid(coarse, candidates, args.patch_size, maximum)
        elif name == "original-benefit-oracle":
            # This is deliberately GT-informed and exists only to test whether the
            # original target itself is useful after merge/fusion.
            values = calculate_patch_benefits_for_patches(coarse, record["individual_patch_probs"], record["target"], candidates,
                args.patch_size, lambda_fp=args.benefit_lambda_fp, threshold=args.benefit_threshold)
            ranked = sorted(enumerate(values), key=lambda item: (-item[1].benefit, item[0]))
            result[(name, None)] = [candidates[index] for index, _ in ranked]
        else:
            result[(name, None)] = SELECTORS[name](coarse, candidates, args.patch_size, maximum)
    return result


def evaluate_image(record: dict, image_id: str, args: argparse.Namespace) -> list[dict]:
    candidate_coords = [tuple(c) for c in record["candidate_coordinates"]]
    patch_lookup = {tuple(coord): index for index, coord in enumerate(record["coordinates"])}
    if set(candidate_coords) != set(patch_lookup):
        raise ValueError(f"cache candidates and Patch U-Net coordinates differ for {image_id}")
    coarse = _as_2d(record["coarse_probs"])
    target = _as_2d(record["target"])
    if coarse.shape != target.shape:
        raise ValueError(f"cache geometry mismatch for {image_id}: coarse_probs={tuple(coarse.shape)}, target={tuple(target.shape)}")
    patches = torch.as_tensor(record["individual_patch_probs"])
    expected = (len(record["coordinates"]), 1, args.patch_size, args.patch_size)
    if tuple(patches.shape) != expected:
        raise ValueError(f"individual_patch_probs for {image_id} must have shape {expected}; got {tuple(patches.shape)}")
    result = []
    for (selector, seed), ranking in rankings(record, args, image_id).items():
        for budget in args.budgets:
            selected = ranking[:min(budget, len(ranking))]
            indices = [patch_lookup[coordinate] for coordinate in selected]
            patch, _ = weighted_reconstruct(coarse, patches[indices], selected, args.patch_size, args.overlap_weight)
            diagnostics = coverage_metrics(target, coarse, selected, args.patch_size, args.threshold)
            for alpha in args.fusion_alphas:
                accumulator = SegmentationMetricsAccumulator(args.threshold)
                per_image = accumulator.update(fuse_probabilities(coarse, patch, alpha), target)
                result.append({"selector": selector, "random_seed": seed, "configuration": f"{args.overlap_weight}_a{alpha:g}",
                    "fusion_alpha": alpha, "overlap_weight": args.overlap_weight, "threshold": args.threshold,
                    "requested_budget": budget, "image_id": image_id, "candidate_count": len(candidate_coords),
                    "actual_selected_patch_count": len(selected), "selected_indices": indices,
                    "accumulator_state": accumulator.state_dict(), **diagnostics, **per_image})
    return result


def aggregate(output: Path, config: dict, elapsed: float) -> list[dict]:
    groups: dict[tuple, dict] = {}
    fields = ("tp", "fp", "fn", "matched", "lesions", "false_positives", "empty_image_false_positives", "empty_images", "image_count")
    for path in sorted((output / "intermediate" / "images").glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("configuration") != config:
            raise ValueError(f"incompatible per-image result: {path}")
        for row in saved["rows"]:
            key = tuple(row[name] for name in ("selector", "random_seed", "configuration", "fusion_alpha", "overlap_weight", "threshold", "requested_budget"))
            group = groups.setdefault(key, {"rows": [], "accumulator": SegmentationMetricsAccumulator(row["threshold"])})
            state = row["accumulator_state"]
            for field in fields:
                setattr(group["accumulator"], field, getattr(group["accumulator"], field) + int(state[field]))
            group["rows"].append(row)
    rows = []
    for key, group in groups.items():
        selected = sum(r["actual_selected_patch_count"] for r in group["rows"])
        candidates = sum(r["candidate_count"] for r in group["rows"])
        total = lambda name: sum(int(r[name]) for r in group["rows"])
        diagnostics = {
            "retinal_area_coverage": total("covered_pixels") / total("pixels"),
            "positive_pixel_coverage": total("covered_positive_pixels") / total("positive_pixels") if total("positive_pixels") else 1.0,
            "lesion_coverage": total("covered_lesions") / total("lesions") if total("lesions") else 1.0,
            "missed_lesion_coverage": total("covered_missed_lesions") / total("missed_lesions") if total("missed_lesions") else 1.0,
            "mean_overlap_pixels": total("overlap_pixels") / len(group["rows"]),
            "overlap_fraction": total("overlap_pixels") / total("selected_patch_area") if total("selected_patch_area") else 0.0,
        }
        selector, seed, name, alpha, weight, threshold, budget = key
        rows.append({"selector": selector, "configuration": name, "fusion_alpha": alpha, "overlap_weight": weight,
            "threshold": threshold, "requested_budget": budget, "random_seed": "" if seed is None else seed,
            "images": len(group["rows"]), "total_candidate_patches": candidates, "total_selected_patches": selected,
            "mean_selected_patches": selected / len(group["rows"]), "candidate_fraction": selected / candidates if candidates else 0.0,
            **diagnostics, **group["accumulator"].compute(), "cached_analysis_seconds": elapsed})
    return sorted(rows, key=lambda r: (r["selector"], str(r["random_seed"]), r["fusion_alpha"], r["requested_budget"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--patch-size", type=int, required=True); parser.add_argument("--budgets", type=int, nargs="+", default=[0, 5, 10, 25])
    parser.add_argument("--fusion-alphas", type=float, nargs="+", default=[.5, 1.0]); parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--overlap-weight", choices=("uniform", "hann"), default="uniform")
    parser.add_argument("--selectors", choices=("random", "probability", "uncertainty", "learned", "hybrid", "original-benefit-oracle"), nargs="+", default=["random", "probability", "uncertainty"])
    parser.add_argument("--selector-checkpoint", type=Path, help="Production MLP checkpoint; required with learned selector")
    parser.add_argument("--hybrid-mlp-weight", type=float, default=.75)
    parser.add_argument("--benefit-lambda-fp", type=float, default=1.0, help="Only for non-deployable original-benefit-oracle")
    parser.add_argument("--benefit-threshold", type=float, default=.5, help="Only for non-deployable original-benefit-oracle")
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[42, 123, 456, 789, 2026])
    parser.add_argument("--max-images", type=int); parser.add_argument("--threads", type=int); parser.add_argument("--progress-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.patch_size <= 0 or args.progress_every <= 0 or any(x < 0 for x in args.budgets) or any(not 0 <= x <= 1 for x in args.fusion_alphas + [args.threshold, args.benefit_threshold]) or args.benefit_lambda_fp < 0: parser.error("invalid sizes, budgets, or probabilities")
    if ("learned" in args.selectors or "hybrid" in args.selectors) and args.selector_checkpoint is None: parser.error("--selector-checkpoint is required with learned or hybrid selection")
    if not 0 <= args.hybrid_mlp_weight <= 1: parser.error("--hybrid-mlp-weight must be in [0,1]")
    args.learned = args.hybrid = None
    if args.selector_checkpoint is not None:
        model, scaler, checkpoint_metadata = load_selector_checkpoint(args.selector_checkpoint)
        args.learned = LearnedBenefitSelector(model, scaler, checkpoint_metadata["feature_names"])
        args.hybrid = RankNormalizedHybridSelector(model, scaler, checkpoint_metadata["feature_names"], mlp_weight=args.hybrid_mlp_weight)
    if args.threads:
        if args.threads < 1: parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    output = Path(args.output_dir)
    if output.exists() and not args.resume and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}; choose a new directory or use --resume")
    output.mkdir(parents=True, exist_ok=True); log = logger_for(output)
    cache = PredictionCache(args.cache_dir)
    manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8")); cache.metadata = manifest.get("metadata")
    if manifest.get("cache_version") != 1 or not isinstance(cache.metadata, dict): raise ValueError("invalid cache manifest")
    if cache.metadata.get("patch_size") != args.patch_size: parser.error("--patch-size must match cache provenance")
    ids = cache.image_ids(); ids = ids[:args.max_images] if args.max_images else ids
    if not ids: raise ValueError("no cached images")
    config = configuration(args, cache.metadata, ids)
    state_path = output / "resume_state.json"
    if state_path.exists():
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        if previous.get("configuration") != config: raise ValueError("incompatible resume metadata or output directory")
        if not args.resume: raise FileExistsError("output already has state; use --resume")
    else:
        atomic_json(state_path, {"configuration": config, "completed_image_ids": []})
    completed = set(json.loads(state_path.read_text(encoding="utf-8"))["completed_image_ids"])
    log.info("Starting cached heuristic comparison"); log.info("Selectors: %s", ", ".join(args.selectors)); log.info("Budgets: %s | Fusion alphas: %s | Random seeds: %s", args.budgets, args.fusion_alphas, args.random_seeds)
    started = time.perf_counter()
    for number, image_id in enumerate(ids, 1):
        if image_id not in completed:
            record = cache.load(image_id)
            if record is None: raise ValueError(f"invalid cache record: {image_id}")
            rows = evaluate_image(record, image_id, args)
            atomic_json(output / "intermediate" / "images" / f"{image_id}.json", {"configuration": config, "image_id": image_id, "rows": rows})
            completed.add(image_id); atomic_json(state_path, {"configuration": config, "completed_image_ids": sorted(completed)})
        if number % args.progress_every == 0 or number == len(ids):
            elapsed = time.perf_counter() - started; eta = elapsed * (len(ids) - number) / number
            ram = rss_gib(); log.info("[%d/%d] image=%s | elapsed=%.0fs | ETA=%.0fs%s", number, len(ids), image_id, elapsed, eta, f" | RAM={ram:.2f} GiB" if ram is not None else "")
    elapsed = time.perf_counter() - started; rows = aggregate(output, config, elapsed)
    write_csv(output / "heuristic_selector_comparison.csv", rows)
    random_rows = [row for row in rows if row["selector"] == "random"]
    aggregate_rows = []
    for key in sorted({tuple(r[n] for n in ("configuration", "fusion_alpha", "overlap_weight", "threshold", "requested_budget")) for r in random_rows}):
        matching = [r for r in random_rows if tuple(r[n] for n in ("configuration", "fusion_alpha", "overlap_weight", "threshold", "requested_budget")) == key]
        aggregate_rows.append({"selector": "random", "configuration": key[0], "fusion_alpha": key[1], "overlap_weight": key[2], "threshold": key[3], "requested_budget": key[4], "seeds": len(matching), **{f"{metric}_{suffix}": float(fn([r[metric] for r in matching])) for metric in ("dice", "iou", "precision", "sensitivity", "lesion_sensitivity", "false_positives_per_image") for suffix, fn in (("mean", np.mean), ("std", np.std))}})
    write_csv(output / "random_seed_aggregate.csv", aggregate_rows)
    atomic_json(output / "summary.json", {"configuration": config, "images_completed": len(completed), "cached_analysis_seconds": elapsed, "peak_rss_gib": rss_gib(), "rows": rows})
    log.info("Completed in %.1fs; results=%s", elapsed, output / "heuristic_selector_comparison.csv")


if __name__ == "__main__":
    main()
