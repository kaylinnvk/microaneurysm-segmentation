import pytest
import torch

from src.diagnostics.cached_analysis import (
    PredictionCache,
    candidate_coverage,
    fuse_probabilities,
    lesion_complementarity,
    oracle_select,
    oracle_select_dice_gain,
    threshold_sweep,
    weighted_reconstruct,
)


def test_reconstruction_fusion_and_uncovered(tmp_path):
    coarse = torch.zeros(4, 4); patches = torch.ones(1, 1, 2, 2)
    merged, coverage = weighted_reconstruct(coarse, patches, [(1, 1)], 2, "hann")
    assert merged[0, 0] == 0 and torch.all(merged[1:3, 1:3] == 1) and coverage[1, 1] > 0
    assert torch.allclose(fuse_probabilities(coarse, merged, .25), merged * .25)


def test_empty_selection_overlap_average_and_fusion_endpoints():
    coarse = torch.full((3, 3), .2)
    empty, _ = weighted_reconstruct(coarse, torch.empty(0, 1, 2, 2), [], 2)
    assert torch.equal(empty, coarse)
    patches = torch.stack((torch.zeros(1, 2, 2), torch.ones(1, 2, 2)))
    reconstructed, _ = weighted_reconstruct(coarse, patches, [(0, 0), (1, 1)], 2)
    assert reconstructed[1, 1] == .5
    assert torch.equal(fuse_probabilities(coarse, reconstructed, 0), coarse)
    assert torch.equal(fuse_probabilities(coarse, reconstructed, 1), reconstructed)


def test_metrics_oracle_and_coverage():
    target = torch.tensor([[1., 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    record = {"patch_probs": target, "target": target}
    assert threshold_sweep([record], [.5])[0]["dice"] == 1
    assert oracle_select(target, [(0, 0), (2, 0)], 2, 1) == [(0, 0)]
    assert candidate_coverage(target, [(0, 0)], 2)["coverage"] == .5
    assert lesion_complementarity(torch.zeros_like(target), target, target, .5)["refined_only"] == 2


def test_oracle_uses_marginal_coverage_and_enforces_budget():
    target = torch.tensor([[1., 1, 1, 1, 0], [0., 0, 0, 0, 0]])
    # Raw scores tie, but the second patch overlaps the first; the third adds a new pixel.
    candidates = [(0, 0), (1, 0), (2, 0)]
    assert oracle_select(target, candidates, 2, 2) == [(0, 0), (2, 0)]
    assert len(oracle_select(target, candidates, 2, 99)) == 3


def test_dice_gain_oracle_accounts_for_false_positives():
    coarse = torch.full((2, 4), .6)
    target = torch.tensor([[1., 0, 0, 0], [0., 0, 0, 0]])
    # The positive-containing patch is neutral; the all-zero patch removes FPs.
    patches = torch.stack((torch.full((1, 2, 2), .6), torch.zeros(1, 2, 2)))
    coordinates = [(0, 0), (2, 0)]
    assert oracle_select(target, coordinates, 2, 1) == [(0, 0)]
    assert oracle_select_dice_gain(coarse, patches, coordinates, target, 2, 1) == [(2, 0)]


def test_cache_rejects_bad_metadata(tmp_path):
    metadata = {"run": "synthetic", "patch_size": 2}; cache = PredictionCache(tmp_path, metadata)
    record = {"coarse_probs": torch.zeros(2, 2), "patch_probs": torch.zeros(2, 2), "target": torch.zeros(2, 2),
              "coordinates": [], "candidate_coordinates": [],
              "individual_patch_probs": torch.empty(0, 1, 2, 2)}
    cache.save("a", record); assert cache.complete("a")
    other = PredictionCache(tmp_path, {"run": "other", "patch_size": 2}); assert other.load("a") is None
    incomplete = dict(record); incomplete.pop("individual_patch_probs")
    with pytest.raises(ValueError, match="invalid prediction"):
        cache.save("incomplete", incomplete)
