"""Model-free cache I/O and diagnostic calculations.

All functions operate on CPU tensors/arrays.  Cache records intentionally keep
probabilities unthresholded; thresholds are an analysis-time choice.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from src.evaluation.metrics import SegmentationMetricsAccumulator

CACHE_VERSION = 1


def _as_2d(value: torch.Tensor | np.ndarray) -> torch.Tensor:
    result = torch.as_tensor(value).detach().cpu().float()
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != 2:
        raise ValueError("probabilities and masks must have shape [H,W] or [1,H,W]")
    return result


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PredictionCache:
    """Validated, resumable per-image cache stored as ``images/<id>.pt``.

    ``run.json`` is immutable provenance supplied by inference. A record is
    valid only when its metadata equals this provenance and tensor geometry is
    internally consistent, so half-written or stale records are skipped.
    """
    def __init__(self, root: str | Path, metadata: dict | None = None):
        self.root = Path(root)
        self.images = self.root / "images"
        self.metadata = metadata

    @property
    def manifest_path(self) -> Path:
        return self.root / "run.json"

    def initialize(self) -> None:
        if self.metadata is None:
            raise ValueError("metadata is required to initialize a cache")
        self.images.mkdir(parents=True, exist_ok=True)
        payload = {"cache_version": CACHE_VERSION, "metadata": self.metadata}
        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != payload:
                raise ValueError("existing cache provenance does not match requested run")
        else:
            self._atomic_json(self.manifest_path, payload)

    @staticmethod
    def _atomic_json(path: Path, payload: dict) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)

    def _path(self, image_id: str) -> Path:
        if not image_id or any(part in image_id for part in ("/", "\\", "..")):
            raise ValueError("image_id must be a safe filename")
        return self.images / f"{image_id}.pt"

    def save(self, image_id: str, record: dict) -> Path:
        if self.metadata is None:
            raise ValueError("metadata is required to save a cache record")
        self.initialize()
        payload = dict(record)
        payload.update({"cache_version": CACHE_VERSION, "image_id": image_id,
                        "metadata": self.metadata})
        if not self._valid(payload):
            raise ValueError("refusing to save an invalid prediction record")
        destination = self._path(image_id)
        with tempfile.NamedTemporaryFile(dir=self.images, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def _valid(self, record: object) -> bool:
        if not isinstance(record, dict) or record.get("cache_version") != CACHE_VERSION:
            return False
        if self.metadata is not None and record.get("metadata") != self.metadata:
            return False
        required = {
            "image_id", "coarse_probs", "patch_probs", "target",
            "coordinates", "candidate_coordinates", "individual_patch_probs",
        }
        if not required.issubset(record):
            return False
        try:
            coarse, patch, target = (_as_2d(record[k]) for k in ("coarse_probs", "patch_probs", "target"))
            if (coarse.shape != patch.shape or coarse.shape != target.shape
                    or not torch.isfinite(coarse).all()
                    or not torch.isfinite(patch).all()):
                return False
            patch_size = self.metadata.get("patch_size") if self.metadata else None
            individual = torch.as_tensor(record["individual_patch_probs"])
            if (not isinstance(patch_size, int) or patch_size <= 0
                    or individual.shape != (
                        len(record["coordinates"]), 1, patch_size, patch_size
                    )
                    or individual.dtype != torch.float32
                    or not torch.isfinite(individual).all()):
                return False
            for name in ("coordinates", "candidate_coordinates"):
                values = record[name]
                if len(values) != len(set(map(tuple, values))): return False
                if any(len(c) != 2 or not all(isinstance(v, (int, np.integer)) for v in c) for c in values): return False
        except (KeyError, TypeError, ValueError):
            return False
        return True

    def load(self, image_id: str) -> dict | None:
        path = self._path(image_id)
        if not path.is_file(): return None
        try:
            record = torch.load(path, map_location="cpu", weights_only=False)
        except (EOFError, OSError, pickle.UnpicklingError, RuntimeError):
            return None
        return record if self._valid(record) else None

    def complete(self, image_id: str) -> bool:
        return self.load(image_id) is not None

    def iter_records(self) -> Iterator[dict]:
        if not self.images.is_dir(): return
        for path in sorted(self.images.glob("*.pt")):
            record = self.load(path.stem)
            if record is not None: yield record

    def image_ids(self) -> list[str]:
        """Return cache file stems without loading their tensor payloads."""
        if not self.images.is_dir():
            return []
        return [path.stem for path in sorted(self.images.glob("*.pt"))]


def weighted_reconstruct(coarse_probs, patch_probabilities, coordinates, patch_size: int,
                         weights: str = "uniform") -> tuple[torch.Tensor, torch.Tensor]:
    """Overlap-average patch probabilities; retain coarse values where uncovered."""
    coarse = _as_2d(coarse_probs)
    patches = torch.as_tensor(patch_probabilities).detach().cpu().float()
    if patches.ndim == 3: patches = patches[:, None]
    if patches.ndim != 4 or patches.shape[1:] != (1, patch_size, patch_size) or len(patches) != len(coordinates):
        raise ValueError("patch probabilities and coordinates do not match patch_size")
    if weights not in {"uniform", "hann"}: raise ValueError("weights must be uniform or hann")
    window = torch.ones((patch_size, patch_size))
    if weights == "hann":
        w = torch.hann_window(patch_size, periodic=False).clamp_min(1e-3)
        window = torch.outer(w, w)
    summed, coverage = torch.zeros_like(coarse), torch.zeros_like(coarse)
    height, width = coarse.shape
    for probability, (x, y) in zip(patches[:, 0], coordinates):
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height: raise ValueError("coordinate is outside image")
        summed[y:y + patch_size, x:x + patch_size] += probability * window
        coverage[y:y + patch_size, x:x + patch_size] += window
    return torch.where(coverage > 0, summed / coverage.clamp_min(1e-12), coarse), coverage


def fuse_probabilities(coarse, patch, alpha: float = 0.5, mode: str = "linear") -> torch.Tensor:
    coarse, patch = _as_2d(coarse), _as_2d(patch)
    if coarse.shape != patch.shape or not 0 <= alpha <= 1: raise ValueError("invalid fusion inputs")
    if mode == "linear": return (1 - alpha) * coarse + alpha * patch
    if mode == "max": return torch.maximum(coarse, patch)
    if mode == "product": return coarse * patch
    raise ValueError("mode must be linear, max, or product")


def threshold_sweep(records: Iterable[dict], thresholds: Iterable[float], prediction_key: str = "patch_probs") -> list[dict]:
    records = list(records); results = []
    for threshold in thresholds:
        accumulator = SegmentationMetricsAccumulator(float(threshold))
        for record in records: accumulator.update(record[prediction_key], record["target"])
        results.append({"threshold": float(threshold), **accumulator.compute()})
    return results


def precision_recall_curve(records: Iterable[dict], thresholds: Iterable[float], prediction_key: str = "patch_probs") -> list[dict]:
    return [{"threshold": row["threshold"], "precision": row["precision"], "recall": row["sensitivity"]}
            for row in threshold_sweep(records, thresholds, prediction_key)]


def lesion_complementarity(coarse, refined, target, threshold: float) -> dict:
    def hits(probability):
        pred = (_as_2d(probability).numpy() >= threshold).astype(np.uint8)
        gt = (_as_2d(target).numpy() > 0).astype(np.uint8)
        _pc, pl = cv2.connectedComponents(pred, connectivity=8); gc, gl = cv2.connectedComponents(gt, connectivity=8)
        gc -= 1
        return {i for i in range(1, gc + 1) if np.any((gl == i) & (pl > 0))}, gc
    coarse_hits, count = hits(coarse); refined_hits, _ = hits(refined)
    return {"lesions": count, "both": len(coarse_hits & refined_hits), "coarse_only": len(coarse_hits - refined_hits),
            "refined_only": len(refined_hits - coarse_hits), "neither": count - len(coarse_hits | refined_hits)}


def candidate_coverage(target, coordinates, patch_size: int) -> dict:
    gt = (_as_2d(target).numpy() > 0).astype(np.uint8); count, labels = cv2.connectedComponents(gt, connectivity=8); count -= 1
    covered = np.zeros_like(gt, dtype=bool)
    height, width = gt.shape
    for x, y in coordinates:
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
            raise ValueError("coordinate is outside image")
        covered[y:y + patch_size, x:x + patch_size] = True
    hits = sum(bool(np.any((labels == i) & covered)) for i in range(1, count + 1))
    return {"lesions": count, "covered_lesions": hits, "coverage": hits / count if count else 1.0,
            "covered_positive_pixels": int((covered & (gt > 0)).sum()), "positive_pixels": int(gt.sum())}


def oracle_select(target, coordinates, patch_size: int, budget: int) -> list[tuple[int, int]]:
    """Greedily select by marginal GT-positive pixels, stable by input order.

    This diagnostic-only oracle accounts for duplicated coverage among
    overlapping patches. It is greedy rather than a globally optimal maximum
    coverage oracle and must never be used by a deployable selector.
    """
    if budget < 0: raise ValueError("budget must be non-negative")
    gt = _as_2d(target) > 0
    height, width = gt.shape
    remaining = list(enumerate(coordinates))
    selected: list[tuple[int, int]] = []
    covered = torch.zeros_like(gt, dtype=torch.bool)
    for _ in range(min(budget, len(remaining))):
        scores = []
        for index, (x, y) in remaining:
            if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
                raise ValueError("coordinate is outside image")
            score = int((
                gt[y:y + patch_size, x:x + patch_size]
                & ~covered[y:y + patch_size, x:x + patch_size]
            ).sum())
            scores.append((score, -index, index, (x, y)))
        _, _, chosen_index, chosen = max(scores)
        x, y = chosen
        covered[y:y + patch_size, x:x + patch_size] |= gt[y:y + patch_size, x:x + patch_size]
        selected.append(chosen)
        remaining = [item for item in remaining if item[0] != chosen_index]
    return selected


def oracle_select_dice_gain(
    coarse_probs, patch_probabilities, coordinates, target, patch_size: int,
    budget: int, threshold: float = 0.5, alpha: float = 1.0,
    weights: str = "uniform",
) -> list[tuple[int, int]]:
    """Greedily maximize *per-image* pixel Dice after each patch addition.

    At each step every remaining candidate is evaluated with the same weighted
    reconstruction and linear fusion rule used by analysis. Only pixels in
    that candidate's footprint are reconsidered, making the cost practical
    for diagnostic grids. This is a greedy local objective, not a global
    combinatorial Dice optimum, and uses ground truth exclusively for oracle
    diagnostics. Dataset-global pooled Dice is computed only afterwards by
    aggregating the independently selected image results. The procedure always
    returns ``min(budget, candidate_count)`` selections, even when a marginal
    Dice gain is zero or negative, so requested budgets remain comparable.
    """
    if budget < 0 or not 0 <= threshold <= 1 or not 0 <= alpha <= 1:
        raise ValueError("budget must be non-negative and threshold/alpha in [0,1]")
    coarse = _as_2d(coarse_probs)
    truth = _as_2d(target) > 0
    patches = torch.as_tensor(patch_probabilities).detach().cpu().float()
    if patches.ndim == 3:
        patches = patches[:, None]
    if (patches.ndim != 4 or patches.shape != (len(coordinates), 1, patch_size, patch_size)
            or not torch.isfinite(patches).all()):
        raise ValueError("patch probabilities and coordinates do not match patch_size")
    if weights not in {"uniform", "hann"}:
        raise ValueError("weights must be uniform or hann")
    window = torch.ones((patch_size, patch_size))
    if weights == "hann":
        edge = torch.hann_window(patch_size, periodic=False).clamp_min(1e-3)
        window = torch.outer(edge, edge)

    height, width = coarse.shape
    for x, y in coordinates:
        if x < 0 or y < 0 or x + patch_size > width or y + patch_size > height:
            raise ValueError("coordinate is outside image")
    patch_sum = torch.zeros_like(coarse)
    patch_weight = torch.zeros_like(coarse)
    refined = coarse.clone()
    fused = coarse.clone()
    current_prediction = fused >= threshold
    tp = int((current_prediction & truth).sum())
    fp = int((current_prediction & ~truth).sum())
    positives = int(truth.sum())
    remaining = list(range(len(coordinates)))
    selected: list[tuple[int, int]] = []

    def dice(candidate_tp: int, candidate_fp: int) -> float:
        fn = positives - candidate_tp
        denominator = 2 * candidate_tp + candidate_fp + fn
        return 2 * candidate_tp / denominator if denominator else 1.0

    for _ in range(min(budget, len(remaining))):
        scores = []
        for index in remaining:
            x, y = coordinates[index]
            region = (slice(y, y + patch_size), slice(x, x + patch_size))
            old_prediction = current_prediction[region]
            local_truth = truth[region]
            new_weight = patch_weight[region] + window
            new_refined = (patch_sum[region] + patches[index, 0] * window) / new_weight
            new_fused = (1 - alpha) * coarse[region] + alpha * new_refined
            new_prediction = new_fused >= threshold
            candidate_tp = tp - int((old_prediction & local_truth).sum()) + int((new_prediction & local_truth).sum())
            candidate_fp = fp - int((old_prediction & ~local_truth).sum()) + int((new_prediction & ~local_truth).sum())
            scores.append((dice(candidate_tp, candidate_fp), -index, index))
        _, _, chosen_index = max(scores)
        x, y = coordinates[chosen_index]
        region = (slice(y, y + patch_size), slice(x, x + patch_size))
        old_prediction = current_prediction[region]
        local_truth = truth[region]
        patch_sum[region] += patches[chosen_index, 0] * window
        patch_weight[region] += window
        refined[region] = patch_sum[region] / patch_weight[region]
        fused[region] = (1 - alpha) * coarse[region] + alpha * refined[region]
        new_prediction = fused[region] >= threshold
        tp += -int((old_prediction & local_truth).sum()) + int((new_prediction & local_truth).sum())
        fp += -int((old_prediction & ~local_truth).sum()) + int((new_prediction & ~local_truth).sum())
        current_prediction[region] = new_prediction
        selected.append(coordinates[chosen_index])
        remaining.remove(chosen_index)
    return selected
