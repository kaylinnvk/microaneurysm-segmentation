"""Inspect OOF selector targets and ranking quality without model inference.

The input NPZ is the immutable output of ``generate_selector_targets.py``.
This script never regenerates labels or trains a model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.selector import load_selector_checkpoint
from src.selection.features import FEATURE_NAMES


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, including ties, without a scipy dependency."""
    order = np.argsort(values, kind="mergesort")
    ranked = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranked


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def _finite_summary(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {key: None for key in ("mean", "std", "min", "p01", "p25", "p50", "p75", "p99", "max")}
    keys = ("mean", "std", "min", "p01", "p25", "p50", "p75", "p99", "max")
    vals = (np.mean(finite), np.std(finite), np.min(finite), *np.quantile(finite, [.01, .25, .5, .75, .99]), np.max(finite))
    return {key: float(value) for key, value in zip(keys, vals)}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {"features", "benefits", "train", "valid", "image_ids", "coordinates", "fold_ids", "feature_names"}
        if missing := required - set(data.files):
            raise ValueError(f"Missing selector target arrays: {sorted(missing)}")
        values = {key: data[key] for key in required}
    n = len(values["benefits"])
    if values["features"].shape != (n, len(FEATURE_NAMES)) or values["coordinates"].shape != (n, 2):
        raise ValueError("Unexpected feature or coordinate shape")
    if values["train"].shape != (n,) or values["valid"].shape != (n,) or np.any(values["train"] & values["valid"]):
        raise ValueError("Invalid train/valid masks")
    if tuple(values["feature_names"].tolist()) != FEATURE_NAMES:
        raise ValueError("NPZ feature ordering differs from production FEATURE_NAMES")
    if not np.isfinite(values["features"]).all() or not np.isfinite(values["benefits"]).all():
        raise ValueError("NPZ contains non-finite features or benefits")
    return values


def dataset_rows(data: dict[str, np.ndarray]) -> tuple[list[dict], list[dict], list[dict]]:
    benefits, ids, folds, features = (data[key] for key in ("benefits", "image_ids", "fold_ids", "features"))
    roles = {"train": data["train"], "valid": data["valid"]}
    overview, image_rows, feature_rows = [], [], []
    for role, mask in roles.items():
        idx = np.flatnonzero(mask)
        subset = benefits[idx]
        overview.append({"role": role, "patches": len(idx), "images": len(set(ids[idx].tolist())),
                         "positive_fraction": float(np.mean(subset > 0)), "zero_fraction": float(np.mean(subset == 0)),
                         "negative_fraction": float(np.mean(subset < 0)), **_finite_summary(subset)})
        for image_id in sorted(set(ids[idx].tolist())):
            rows = idx[ids[idx] == image_id]; target = benefits[rows]
            image_rows.append({"role": role, "image_id": image_id, "fold_id": str(folds[rows[0]]), "patches": len(rows),
                               "has_positive": bool(np.any(target > 0)), "positive_fraction": float(np.mean(target > 0)),
                               "zero_fraction": float(np.mean(target == 0)), "negative_fraction": float(np.mean(target < 0)), **_finite_summary(target)})
        for column, name in enumerate(FEATURE_NAMES):
            for group, group_mask in (("all", np.ones(len(idx), bool)), ("positive", subset > 0), ("zero", subset == 0), ("negative", subset < 0)):
                values = features[idx[group_mask], column]
                feature_rows.append({"role": role, "feature": name, "benefit_group": group, "count": len(values),
                                     "nonfinite": int((~np.isfinite(values)).sum()), **_finite_summary(values)})
    return overview, image_rows, feature_rows


def correlation_rows(data: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for role, mask in (("train", data["train"]), ("valid", data["valid"])):
        x, y = data["features"][mask], data["benefits"][mask]
        for i, name in enumerate(FEATURE_NAMES):
            rows.append({"role": role, "kind": "feature_target", "feature_a": name, "feature_b": "benefit",
                         "pearson": None if np.ptp(x[:, i]) == 0 or np.ptp(y) == 0 else float(np.corrcoef(x[:, i], y)[0, 1]),
                         "spearman": spearman(x[:, i], y)})
        for i, left in enumerate(FEATURE_NAMES):
            for j, right in enumerate(FEATURE_NAMES):
                rows.append({"role": role, "kind": "feature_feature", "feature_a": left, "feature_b": right,
                             "pearson": None if np.ptp(x[:, i]) == 0 or np.ptp(x[:, j]) == 0 else float(np.corrcoef(x[:, i], x[:, j])[0, 1]),
                             "spearman": spearman(x[:, i], x[:, j])})
    return rows


def ranking_rows(data: dict[str, np.ndarray], checkpoint: Path) -> tuple[list[dict], dict]:
    model, scaler, meta = load_selector_checkpoint(checkpoint)
    if tuple(meta["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Checkpoint feature ordering differs from production FEATURE_NAMES")
    valid = data["valid"]
    x, y = data["features"][valid], data["benefits"][valid]
    with torch.no_grad():
        predicted = model(scaler.transform(torch.from_numpy(x).float())).cpu().numpy()
    ids, folds = data["image_ids"][valid], data["fold_ids"][valid]
    baselines = {"mlp": predicted, "zero": np.zeros_like(y), "training_mean": np.full_like(y, float(data["benefits"][data["train"]].mean())),
                 "prob_max": x[:, 0], "entropy_mean": x[:, 5], "original_benefit": y}
    rows = []
    per_image: dict[tuple[str, int], list[dict]] = {}
    for name, scores in baselines.items():
        for image_id in sorted(set(ids.tolist())):
            index = np.flatnonzero(ids == image_id); target = y[index]; image_scores = scores[index]
            order = np.argsort(-image_scores, kind="mergesort")
            shifted = target - target.min(); ideal = np.sort(shifted)[::-1]
            for k in (5, 10, 25):
                chosen = target[order[:min(k, len(order))]]; discount = 1 / np.log2(np.arange(2, len(chosen) + 2))
                denominator = float((ideal[:len(chosen)] * discount).sum())
                values = {"positive_precision": float(np.mean(chosen > 0)), "negative_rate": float(np.mean(chosen < 0)),
                          "mean_actual_benefit": float(np.mean(chosen)), "summed_standalone_benefit": float(chosen.sum()),
                          "ndcg_shifted_benefit": None if denominator == 0 else float((shifted[order[:len(chosen)]] * discount).sum() / denominator)}
                per_image.setdefault((name, k), []).append(values)
        for k in (5, 10, 25):
            values = per_image[name, k]
            rows.append({"scope": "per_image_aggregate", "method": name, "k": k, "images": len(values),
                         **{field: float(np.mean([value[field] for value in values if value[field] is not None])) if any(value[field] is not None for value in values) else None
                            for field in values[0]}})
    for image_id in sorted(set(ids.tolist())):
        index = np.flatnonzero(ids == image_id); target = y[index]; scores = predicted[index]
        row = {"scope": "image", "method": "mlp", "image_id": image_id, "fold_id": str(folds[index[0]]), "patches": len(index),
               "spearman": spearman(scores, target)}
        order = np.argsort(-scores, kind="mergesort")
        for k in (5, 10, 25):
            selected = target[order[:min(k, len(order))]]
            row.update({f"top{k}_positive_precision": float(np.mean(selected > 0)), f"top{k}_negative_rate": float(np.mean(selected < 0)),
                        f"top{k}_mean_actual_benefit": float(np.mean(selected)), f"top{k}_summed_standalone_benefit": float(selected.sum())})
        rows.append(row)
    mse = lambda scores: float(np.mean((scores - y) ** 2)); mae = lambda scores: float(np.mean(np.abs(scores - y)))
    summary = {"validation_patches": len(y), "validation_images": len(set(ids.tolist())), "mlp_mse": mse(predicted), "mlp_mae": mae(predicted),
               "zero_mse": mse(baselines["zero"]), "training_mean_mse": mse(baselines["training_mean"]),
               "pooled_spearman": spearman(predicted, y), "prediction": _finite_summary(predicted), "checkpoint_history": meta["history"]}
    return rows, summary


def plots(data: dict[str, np.ndarray], output: Path, checkpoint: Path | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for role, mask in (("train", data["train"]), ("valid", data["valid"])):
        axes[0].hist(data["benefits"][mask], bins=60, alpha=.55, label=role)
    axes[0].set(title="Benefit labels", xlabel="standalone lesion benefit"); axes[0].legend()
    if checkpoint:
        model, scaler, _ = load_selector_checkpoint(checkpoint); mask = data["valid"]
        with torch.no_grad(): scores = model(scaler.transform(torch.from_numpy(data["features"][mask]).float())).numpy()
        axes[1].scatter(data["benefits"][mask], scores, s=3, alpha=.25)
        axes[1].set(title="Validation predicted vs actual", xlabel="actual benefit", ylabel="predicted benefit")
    fig.tight_layout(); fig.savefig(output / "selector_diagnostics.png", dpi=160); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True); parser.add_argument("--metadata", type=Path)
    parser.add_argument("--selector-checkpoint", type=Path); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=False)
    data = load_dataset(args.npz)
    if args.metadata:
        json.loads(args.metadata.read_text(encoding="utf-8"))
    overview, images, features = dataset_rows(data)
    _write_csv(args.output_dir / "dataset_summary.csv", overview); _write_csv(args.output_dir / "per_image_summary.csv", images)
    _write_csv(args.output_dir / "feature_summary.csv", features); _write_csv(args.output_dir / "correlations.csv", correlation_rows(data))
    summary = {"npz": str(args.npz.resolve()), "arrays": {key: list(value.shape) for key, value in data.items()}, "dataset": overview}
    if args.selector_checkpoint:
        rows, ranking = ranking_rows(data, args.selector_checkpoint); _write_csv(args.output_dir / "ranking_metrics.csv", rows); summary["ranking"] = ranking
    plots(data, args.output_dir, args.selector_checkpoint)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
