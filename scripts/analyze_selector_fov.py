"""Exploratory FOV-selection audit using existing frozen prediction caches only.

The retinal field of view (FOV) is an approximate diagnostic mask: a native
RGB pixel is retinal when max(R,G,B) > 13.  It is never supplied to a selector,
never filters candidates, and never changes frozen predictions or metrics.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from src.diagnostics.cached_analysis import PredictionCache, _as_2d, fuse_probabilities, weighted_reconstruct
from src.evaluation.metrics import segmentation_metrics
from src.models.selector import load_selector_checkpoint
from src.selection.features import binary_entropy, extract_patch_features, feature_matrix
from src.selection.expanded_features import extract_expanded_patch_features
from src.selection.strategies import LearnedBenefitSelector, RankNormalizedHybridSelector, select_probability, select_random, select_uncertainty

METHODS = ("random", "probability", "uncertainty", "v0", "v4b", "hybrid")
COLORS = {"random":"#8c8c8c", "probability":"#e69f00", "uncertainty":"#0072b2", "v0":"#cc79a7", "v4b":"#009e73", "hybrid":"#d55e00"}


def image_seed(seed: int, image_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\0{image_id}".encode()).digest()[:8], "big")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def load_cache(root: Path) -> PredictionCache:
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if manifest.get("cache_version") != 1 or not isinstance(manifest.get("metadata"), dict):
        raise ValueError(f"Invalid cache manifest: {root / 'run.json'}")
    return PredictionCache(root, metadata=manifest["metadata"])


def rgb_paths(split_csv: Path) -> dict[str, Path]:
    with split_csv.open(newline="", encoding="utf-8") as stream:
        return {row["image_id"]: Path(row["image_path"]) for row in csv.DictReader(stream)}


def fov_mask(path: Path) -> np.ndarray:
    """Repository-compatible approximate FOV: strict native uint8 max(R,G,B)>13."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return np.any(rgb > 13, axis=2)


def candidates(record: dict) -> list[tuple[int, int]]:
    return [tuple(map(int, point)) for point in record["candidate_coordinates"]]


def learned_scores(selector: LearnedBenefitSelector, coarse: torch.Tensor, points: list[tuple[int, int]]) -> torch.Tensor:
    if selector.feature_schema == "original":
        features = feature_matrix(extract_patch_features(coarse, points, 256, .5, 90.0))
    else:
        features = extract_expanded_patch_features(coarse, points, 256, selector.feature_schema)
    if selector.scaler.mean is not None: features = features.to(selector.scaler.mean.device)
    selector.model.eval()
    with torch.no_grad(): return selector.model(selector.scaler.transform(features).to(next(selector.model.parameters()).device)).detach().cpu().ravel()


def score_vector(method: str, coarse: torch.Tensor, points: list[tuple[int, int]], v0, v4b, hybrid) -> tuple[np.ndarray, str]:
    if method == "random": return np.full(len(points), np.nan), "not applicable (random permutation)"
    if method == "probability":
        return np.asarray([coarse[:, y:y+256, x:x+256].max().item() for x, y in points]), "maximum coarse probability"
    if method == "uncertainty":
        entropy = binary_entropy(coarse)
        return np.asarray([entropy[:, y:y+256, x:x+256].mean().item() for x, y in points]), "mean binary entropy"
    selector = v0 if method == "v0" else v4b
    scores = learned_scores(selector, coarse, points)
    if method == "hybrid":
        entropy = binary_entropy(coarse)
        uncertainty = torch.stack([entropy[:, y:y+256, x:x+256].mean() for x, y in points]).cpu()
        scores = hybrid.mlp_weight * hybrid._percentile(scores) + (1 - hybrid.mlp_weight) * hybrid._percentile(uncertainty)
        return scores.numpy(), "0.75 MLP percentile + 0.25 entropy percentile"
    return scores.numpy(), "frozen MLP output"


def full_ranking(method: str, coarse: torch.Tensor, points: list[tuple[int, int]], image_id: str, seed: int, v0, v4b, hybrid) -> list[tuple[int, int]]:
    k = len(points)
    if method == "random": return select_random(coarse, points, 256, k, image_seed(seed, image_id))
    if method == "probability": return select_probability(coarse, points, 256, k)
    if method == "uncertainty": return select_uncertainty(coarse, points, 256, k)
    if method == "v0": return v0(coarse, points, 256, k)
    if method == "v4b": return v4b(coarse, points, 256, k)
    return hybrid(coarse, points, 256, k)


def reconstruction_metrics(record: dict, selected: list[tuple[int, int]]) -> tuple[float, float]:
    coarse = _as_2d(record["coarse_probs"])
    target = _as_2d(record["target"])
    base = segmentation_metrics(coarse[None], target[None], .5)["dice"]
    lookup = {tuple(map(int, c)): i for i, c in enumerate(record["coordinates"])}
    indices = [lookup[c] for c in selected]
    patch, _ = weighted_reconstruct(coarse, torch.as_tensor(record["individual_patch_probs"])[indices], selected, 256, "uniform")
    final = segmentation_metrics(fuse_probabilities(coarse, patch, .5)[None], target[None], .5)["dice"]
    return float(base), float(final)


def plot(output: Path, aggregate: list[dict], patches: list[dict], images: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    methods = list(METHODS); budgets = sorted({int(r["budget"]) for r in aggregate})
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), layout="constrained")
    metrics = [("zero_fov_fraction", "Selected patches with 0% FOV"), ("low_fov_fraction", "Selected patches with <10% FOV"), ("mean_fov_overlap", "Mean patch FOV overlap")]
    for ax, (field, title) in zip(axes, metrics):
        for method in methods:
            rows = [r for r in aggregate if r["method"] == method]
            ax.plot([r[field] for r in rows], [r["budget"] for r in rows]) if False else ax.plot([r["budget"] for r in rows], [r[field] for r in rows], "o-", color=COLORS[method], label=method)
        ax.set(title=title, xlabel="Patch budget K", ylim=(0, 1)); ax.set_xticks(budgets); ax.grid(axis="y", alpha=.25)
    axes[-1].legend(fontsize=7, ncol=2, frameon=False); fig.savefig(output / "fov_selection_rates.png", dpi=300); fig.savefig(output / "fov_selection_rates.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.2 * len(budgets), 3.6), layout="constrained", sharey=False)
    axes = np.atleast_1d(axes)
    for ax, budget in zip(axes, budgets):
        score_methods = [m for m in methods if m != "random"]
        groups = [(m, g) for m in score_methods for g in ("zero_fov", "nonzero_fov")]
        data = [np.asarray([float(r["ranking_score"]) for r in patches if r["budget"] == budget and r["method"] == method and ((r["fov_overlap"] == 0) if group == "zero_fov" else (r["fov_overlap"] > 0)) and np.isfinite(float(r["ranking_score"]))]) for method, group in groups]
        # Matplotlib accepts empty groups, allowing genuine absence of selected
        # background patches to remain visible rather than being imputed.
        positions = np.arange(len(groups)); bp = ax.boxplot(data, positions=positions, widths=.62, showfliers=False, patch_artist=True)
        for box, (method, group) in zip(bp["boxes"], groups): box.set(facecolor=COLORS[method], alpha=.82, hatch="//" if group == "zero_fov" else "")
        ax.set(title=f"K={budget}", xticks=positions, xticklabels=[f"{m}\n{'0% FOV' if g == 'zero_fov' else '>0% FOV'}" for m, g in groups], ylabel="selector score")
        ax.tick_params(axis="x", labelsize=6)
    fig.suptitle("Selected-patch ranking scores: approximate 0% FOV background vs >0% FOV", fontsize=11)
    fig.savefig(output / "fov_score_distributions.png", dpi=300); fig.savefig(output / "fov_score_distributions.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.2 * len(budgets), 3.5), layout="constrained", sharey=True)
    axes = np.atleast_1d(axes)
    for ax, budget in zip(axes, budgets):
        for method in methods:
            rows = [r for r in images if r["budget"] == budget and r["method"] == method]
            ax.scatter([r["zero_fov_fraction"] for r in rows], [r["dice_improvement"] for r in rows], s=11, alpha=.55, color=COLORS[method], label=method)
        ax.axhline(0, color="black", lw=.6); ax.set(title=f"K={budget}", xlabel="Fraction selected at 0% FOV", xlim=(-.03, 1.03))
    axes[0].set_ylabel("Dice improvement vs coarse"); axes[-1].legend(fontsize=7, frameon=False)
    fig.savefig(output / "fov_vs_dice_improvement.png", dpi=300); fig.savefig(output / "fov_vs_dice_improvement.pdf"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ddr", "idrid"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--v0-checkpoint", type=Path, required=True); parser.add_argument("--v4b-checkpoint", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path); parser.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 25])
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[42, 123, 456, 789, 2026]); parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-images", type=int, help="Focused smoke test only; not for report totals.")
    args = parser.parse_args()
    if any(k <= 0 for k in args.budgets) or not args.random_seeds: parser.error("budgets and random seeds must be positive/non-empty")
    torch.set_num_threads(args.threads)
    cache = load_cache(args.cache_dir); patch_size = cache.metadata.get("patch_size")
    if patch_size != 256: raise ValueError(f"Expected frozen 256-pixel patches, got {patch_size}")
    split = args.split_csv or ROOT / f"data/splits/{args.dataset}/test.csv"; paths = rgb_paths(split)
    model, scaler, meta = load_selector_checkpoint(args.v0_checkpoint); v0 = LearnedBenefitSelector(model, scaler, meta["feature_names"])
    model, scaler, meta = load_selector_checkpoint(args.v4b_checkpoint); v4b = LearnedBenefitSelector(model, scaler, meta["feature_names"])
    if v0.feature_schema != "original" or v4b.feature_schema != "v4b": raise ValueError("Expected frozen V0/original and V4b/v4b checkpoints")
    hybrid = RankNormalizedHybridSelector(v4b.model, v4b.scaler, v4b.feature_names, mlp_weight=.75)
    patch_rows: list[dict] = []; image_rows: list[dict] = []
    ids = cache.image_ids(); ids = ids[:args.max_images] if args.max_images else ids
    for number, image_id in enumerate(ids, 1):
        if image_id not in paths: raise KeyError(f"{image_id} absent from {split}")
        record = cache.load(image_id)
        if record is None: raise ValueError(f"Invalid cache record: {image_id}")
        fov = fov_mask(paths[image_id]); coarse = torch.as_tensor(record["coarse_probs"]).float(); coarse = coarse if coarse.ndim == 3 else coarse.unsqueeze(0)
        if tuple(fov.shape) != tuple(coarse.shape[-2:]): raise ValueError(f"RGB/cache shape mismatch for {image_id}: {fov.shape} != {tuple(coarse.shape[-2:])}")
        points = candidates(record); scores_by_method = {m: score_vector(m, coarse, points, v0, v4b, hybrid) for m in METHODS}
        index = {point: i for i, point in enumerate(points)}
        for method in METHODS:
            seeds = args.random_seeds if method == "random" else [None]
            for seed in seeds:
                ranking = full_ranking(method, coarse, points, image_id, 42 if seed is None else seed, v0, v4b, hybrid)
                values, score_label = scores_by_method[method]
                for budget in args.budgets:
                    selected = ranking[:min(budget, len(ranking))]
                    base_dice, final_dice = reconstruction_metrics(record, selected)
                    overlaps = []
                    for rank, (x, y) in enumerate(selected, 1):
                        overlap = float(fov[y:y+256, x:x+256].mean()); overlaps.append(overlap)
                        patch_rows.append({"dataset":args.dataset,"image_id":image_id,"method":method,"random_seed":"" if seed is None else seed,"budget":budget,"rank":rank,"x":x,"y":y,"fov_overlap":overlap,"fov_group":"background" if overlap == 0 else ("low_fov" if overlap < .1 else "retinal"),"ranking_score":values[index[(x,y)]],"score_definition":score_label})
                    image_rows.append({"dataset":args.dataset,"image_id":image_id,"method":method,"random_seed":"" if seed is None else seed,"budget":budget,"selected_patches":len(selected),"zero_fov_count":sum(x == 0 for x in overlaps),"zero_fov_fraction":float(np.mean(np.asarray(overlaps) == 0)),"low_fov_count":sum(x < .1 for x in overlaps),"low_fov_fraction":float(np.mean(np.asarray(overlaps) < .1)),"mean_fov_overlap":float(np.mean(overlaps)),"coarse_dice":base_dice,"final_dice":final_dice,"dice_improvement":final_dice-base_dice})
        print(f"[{number}/{len(ids)}] {image_id}", flush=True)
    aggregate = []
    for dataset in (args.dataset,):
        for method in METHODS:
            for budget in sorted(set(args.budgets)):
                rows = [r for r in image_rows if r["dataset"] == dataset and r["method"] == method and r["budget"] == budget]
                aggregate.append({"dataset":dataset,"method":method,"budget":budget,"image_records":len(rows),"zero_fov_fraction":float(np.mean([r["zero_fov_fraction"] for r in rows])),"low_fov_fraction":float(np.mean([r["low_fov_fraction"] for r in rows])),"mean_fov_overlap":float(np.mean([r["mean_fov_overlap"] for r in rows])),"images_with_zero_fov_fraction":float(np.mean([r["zero_fov_count"] > 0 for r in rows])),"mean_dice_improvement":float(np.mean([r["dice_improvement"] for r in rows]))})
    association = []
    for method in METHODS:
        for budget in sorted(set(args.budgets)):
            rows = [r for r in image_rows if r["method"] == method and r["budget"] == budget]
            x=np.asarray([r["zero_fov_fraction"] for r in rows]); y=np.asarray([r["dice_improvement"] for r in rows]); corr=float(np.corrcoef(x,y)[0,1]) if len(rows)>1 and x.std()>0 and y.std()>0 else np.nan
            association.append({"dataset":args.dataset,"method":method,"budget":budget,"image_records":len(rows),"mean_dice_improvement_with_zero_fov":float(y[x>0].mean()) if np.any(x>0) else np.nan,"mean_dice_improvement_without_zero_fov":float(y[x==0].mean()) if np.any(x==0) else np.nan,"pearson_zero_fov_fraction_vs_dice_improvement":corr})
    score_summary=[]
    for method in METHODS:
        for budget in sorted(set(args.budgets)):
            for group in ("zero_fov", "nonzero_fov"):
                values=np.asarray([float(r["ranking_score"]) for r in patch_rows if r["method"] == method and r["budget"] == budget and ((r["fov_overlap"] == 0) if group == "zero_fov" else (r["fov_overlap"] > 0)) and np.isfinite(float(r["ranking_score"]))])
                score_summary.append({"dataset":args.dataset,"method":method,"budget":budget,"fov_group":group,"selected_patches":len(values),"mean_ranking_score":float(values.mean()) if len(values) else np.nan,"median_ranking_score":float(np.median(values)) if len(values) else np.nan,"p05_ranking_score":float(np.quantile(values,.05)) if len(values) else np.nan,"p95_ranking_score":float(np.quantile(values,.95)) if len(values) else np.nan})
    args.output_dir.mkdir(parents=True, exist_ok=True); write_csv(args.output_dir / "per_patch_fov_diagnostics.csv", patch_rows); write_csv(args.output_dir / "per_image_fov_diagnostics.csv", image_rows); write_csv(args.output_dir / "fov_aggregate.csv", aggregate); write_csv(args.output_dir / "fov_score_distributions.csv", score_summary); write_csv(args.output_dir / "fov_dice_association.csv", association)
    (args.output_dir / "analysis_metadata.json").write_text(json.dumps({"exploratory_post_hoc":True,"fov_definition":"native RGB max(R,G,B) > 13","fov_use":"diagnostic only; selectors and candidates unchanged","dataset":args.dataset,"cache_dir":str(args.cache_dir),"budgets":args.budgets,"random_seeds":args.random_seeds,"fusion_alpha":.5,"threshold":.5,"patch_size":256,"max_images":args.max_images,"v0_checkpoint":str(args.v0_checkpoint),"v4b_checkpoint":str(args.v4b_checkpoint)}, indent=2), encoding="utf-8")
    plot(args.output_dir, aggregate, patch_rows, image_rows)
    print(f"Completed exploratory FOV audit: images={len(ids)} output={args.output_dir}", flush=True)


if __name__ == "__main__": main()
