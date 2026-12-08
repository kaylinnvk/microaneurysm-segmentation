import pytest
import torch
import json
import subprocess
import sys
from pathlib import Path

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


def test_streamed_script_multiconfig_and_resume(tmp_path):
    """The CLI loads synthetic records incrementally and rejects stale resumes."""
    metadata = {"dataset": "synthetic", "patch_size": 2, "patch_threshold": .5,
                "coarse_checkpoint_name": "coarse.pt", "coarse_epoch": 1,
                "patch_checkpoint_name": "patch.pt", "patch_epoch": 1, "precision": "fp32"}
    cache = PredictionCache(tmp_path / "cache", metadata)
    for image_id, target in (("a", torch.tensor([[1., 0.], [0., 0.]])), ("b", torch.zeros(2, 2))):
        cache.save(image_id, {"coarse_probs": torch.zeros(2, 2), "patch_probs": target,
                              "target": target, "coordinates": [(0, 0)],
                              "candidate_coordinates": [(0, 0)],
                              "individual_patch_probs": target[None, None].float()})
    output = tmp_path / "analysis"
    command = [sys.executable, "scripts/analyze_prediction_cache.py", "--cache-dir", str(tmp_path / "cache"),
               "--output-dir", str(output), "--patch-size", "2", "--thresholds", ".5",
               "--fusion-alphas", "0", "1", "--progress-every", "1",
               "--oracle-budgets", "0", "1", "--dice-oracle-budgets", "0", "1"]
    subprocess.run(command, check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["images_completed"] == 2
    assert {row["configuration"] for row in summary["threshold_sweep"]} == {"uniform_a0", "uniform_a1"}
    assert "Baseline [1/2]" in (output / "analysis.log").read_text()
    for filename in ("oracle_budget.csv", "dice_gain_oracle_budget.csv"):
        rows = list(__import__("csv").DictReader((output / filename).open()))
        assert len(rows) == 4
        assert {row["configuration"] for row in rows} == {"uniform_a0", "uniform_a1"}
        assert {row["requested_budget"] for row in rows} == {"0", "1"}
        assert all(row["actual_selected_patch_count_mean"] in {"0.0", "1.0"} for row in rows)
    assert (output / "intermediate" / "oracle_dice_gain" / "uniform_a0" / "a.json").is_file()
    assert (output / "dice_gain_oracle_performance_vs_budget.png").is_file()
    subprocess.run(command + ["--resume"], check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    changed = command.copy(); changed[changed.index("--thresholds") + 1] = ".4"
    failed = subprocess.run(changed + ["--resume"], cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert failed.returncode != 0 and "incompatible" in failed.stderr


@pytest.mark.parametrize("channel_first", [False, True])
def test_cached_heuristic_selector_comparison_is_resumable_and_nested(tmp_path, channel_first):
    """The deployable selector CLI never needs models or a full cache in RAM."""
    metadata = {"dataset": "synthetic", "patch_size": 2, "patch_threshold": .5}
    cache = PredictionCache(tmp_path / ("cache_1hw" if channel_first else "cache_hw"), metadata)
    coarse = torch.tensor([[.1, .1, .8, .8], [.1, .1, .8, .8]])
    target = torch.tensor([[0., 0., 1., 0.], [0., 0., 0., 0.]])
    patches = torch.stack((torch.zeros(1, 2, 2), target[:, :2][None], target[:, 2:][None]))
    # Three candidates give random nested prefixes and a probability winner.
    coords = [(0, 0), (1, 0), (2, 0)]
    cached_coarse = coarse.unsqueeze(0) if channel_first else coarse
    cached_target = target.unsqueeze(0) if channel_first else target
    cache.save("a", {"coarse_probs": cached_coarse, "patch_probs": cached_coarse, "target": cached_target,
                     "coordinates": coords, "candidate_coordinates": coords,
                     "individual_patch_probs": patches.float()})
    output = tmp_path / "selectors"
    command = [sys.executable, "scripts/compare_cached_selectors.py", "--cache-dir", str(cache.root),
               "--output-dir", str(output), "--patch-size", "2", "--budgets", "0", "1", "2",
               "--fusion-alphas", "0", "1", "--random-seeds", "42", "--progress-every", "1"]
    subprocess.run(command, check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    rows = list(__import__("csv").DictReader((output / "heuristic_selector_comparison.csv").open()))
    assert len(rows) == 18  # 3 selectors * 3 budgets * 2 alphas (one random seed)
    assert {row["actual_selected_patch_count"] for row in json.loads((output / "intermediate" / "images" / "a.json").read_text())["rows"] if row["requested_budget"] == 2} == {2}
    per_image = json.loads((output / "intermediate" / "images" / "a.json").read_text())["rows"]
    random_one = next(row for row in per_image if row["selector"] == "random" and row["requested_budget"] == 1 and row["fusion_alpha"] == 0)
    random_two = next(row for row in per_image if row["selector"] == "random" and row["requested_budget"] == 2 and row["fusion_alpha"] == 1)
    assert random_one["selected_indices"] == random_two["selected_indices"][:1]
    coarse_rows = [row for row in rows if row["requested_budget"] == "0" and row["fusion_alpha"] == "0.0"]
    assert len({row["dice"] for row in coarse_rows}) == 1 and all(row["total_selected_patches"] == "0" for row in coarse_rows)
    subprocess.run(command + ["--resume"], check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    bad = command.copy(); bad[bad.index("--budgets") + 1] = "1"
    failed = subprocess.run(bad + ["--resume"], cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert failed.returncode != 0 and "incompatible" in failed.stderr


def test_cached_selector_supports_learned_and_original_benefit_oracle(tmp_path):
    """MLP ranking is deployable; original-benefit ranking is explicitly diagnostic."""
    from src.models.selector import BenefitMLP, FeatureStandardizer, save_selector_checkpoint
    from src.selection.features import FEATURE_NAMES

    metadata = {"dataset": "synthetic", "patch_size": 2, "patch_threshold": .5}
    cache = PredictionCache(tmp_path / "cache", metadata)
    coarse = torch.tensor([[.1, .1, .8, .8], [.1, .1, .8, .8]])
    target = torch.tensor([[0., 0., 1., 0.], [0., 0., 0., 0.]])
    coordinates = [(0, 0), (1, 0), (2, 0)]
    patches = torch.stack((torch.zeros(1, 2, 2), target[:, :2][None], target[:, 2:][None]))
    cache.save("a", {"coarse_probs": coarse, "patch_probs": coarse, "target": target,
                     "coordinates": coordinates, "candidate_coordinates": coordinates,
                     "individual_patch_probs": patches.float()})
    model = BenefitMLP(len(FEATURE_NAMES)); scaler = FeatureStandardizer().fit(torch.zeros(2, len(FEATURE_NAMES)))
    checkpoint = tmp_path / "selector.pt"
    save_selector_checkpoint(checkpoint, model, scaler, FEATURE_NAMES, {}, {"valid_loss": [0.]})
    output = tmp_path / "comparison"
    command = [sys.executable, "scripts/compare_cached_selectors.py", "--cache-dir", str(cache.root),
               "--output-dir", str(output), "--patch-size", "2", "--budgets", "0", "1", "2",
               "--fusion-alphas", ".5", "1", "--selectors", "learned", "original-benefit-oracle",
               "--selector-checkpoint", str(checkpoint), "--progress-every", "1"]
    subprocess.run(command, check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    rows = list(__import__("csv").DictReader((output / "heuristic_selector_comparison.csv").open()))
    assert {row["selector"] for row in rows} == {"learned", "original-benefit-oracle"}
    assert all("overlap_fraction" in row for row in rows)
    saved = json.loads((output / "resume_state.json").read_text())
    assert saved["configuration"]["selector_checkpoint"]["sha256"]
