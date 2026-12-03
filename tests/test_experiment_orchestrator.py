"""Synthetic tests for fair multi-selector experiment orchestration."""

import csv
import json

import torch
from torch import nn

from scripts.run_experiments import plan_runs, run_experiment


class ConstantModel(nn.Module):
    def __init__(self, probability: float):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.logit = torch.logit(torch.tensor(probability)).item()

    def forward(self, inputs):
        return inputs.new_full((inputs.shape[0], 1, *inputs.shape[-2:]), self.logit)


def _samples(image_id="synthetic"):
    return {
        "image": torch.zeros(3, 64, 64),
        "image_id": image_id,
        "metadata": {
            "original_size": (48, 80), "resized_size": (38, 64),
            "scale_x": 64 / 80, "scale_y": 38 / 48,
            "padding": (13, 0, 13, 0),
        },
    }, {
        "image": torch.zeros(3, 48, 80),
        "mask": torch.zeros(1, 48, 80),
        "image_id": image_id,
    }


def test_plan_runs_deduplicates_coarse_and_deterministic_selectors():
    specs = plan_runs(
        ["probability", "uncertainty", "random"], [0, 2], [7, 8],
        include_exhaustive=True,
    )
    assert [spec.method for spec in specs].count("coarse_only") == 1
    assert [(spec.selection_strategy, spec.budget, spec.seed) for spec in specs] == [
        ("probability", 0, None),
        ("probability", 2, None),
        ("uncertainty", 2, None),
        ("random", 2, 7),
        ("random", 2, 8),
        ("probability", None, None),
    ]


def test_experiment_writes_fair_comparison_and_random_summary(tmp_path):
    coarse, original = _samples()
    experiment = run_experiment(
        ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
        dataset="ddr", split="valid",
        strategies=["probability", "uncertainty", "random"], budgets=[0, 1],
        random_seeds=[11, 12], patch_size=16, stride=16, threshold=0.5,
        output_root=tmp_path, provenance={"patch_preprocessing": "baseline"},
    )
    experiment_json = json.loads((experiment / "experiment.json").read_text())
    comparison = list(csv.DictReader((experiment / "comparison.csv").open()))
    random_summary = list(csv.DictReader((experiment / "random_seed_summary.csv").open()))
    run_files = sorted((experiment / "runs").glob("*/run.json"))

    assert experiment_json["shared"]["evaluation_image_ids"] == ["synthetic"]
    assert set(experiment_json["shared"]["candidate_coordinate_sha256"]) == {"synthetic"}
    assert experiment_json["completed_runs"] == 5
    assert experiment_json["failed_runs"] == 0
    assert len(comparison) == 5  # one reference, two deterministic, two random seeds
    assert sum(row["method"] == "coarse_only" for row in comparison) == 1
    assert sum(row["selection_strategy"] == "probability" and row["requested_budget"] == "1" for row in comparison) == 1
    assert {row["seed"] for row in comparison if row["selection_strategy"] == "random"} == {"11", "12"}
    assert len(random_summary) == 1
    assert random_summary[0]["successful_seed_runs"] == "2"
    assert all(row["status"] == "complete" for row in comparison)
    assert len(run_files) == len(comparison)
    candidate_counts = {
        json.loads(path.read_text())["images"][0]["candidate_count"]
        for path in run_files
    }
    assert candidate_counts == {15}
    assert all(json.loads(path.read_text())["threshold"] == 0.5 for path in run_files)


def test_failed_run_is_serialized_and_excluded_from_random_summary(tmp_path):
    coarse, original = _samples()

    def failing_runner(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    experiment = run_experiment(
        ConstantModel(0.2), ConstantModel(0.8), [coarse], [original],
        dataset="ddr", split="valid", strategies=["random"], budgets=[1],
        random_seeds=[3], patch_size=16, stride=16, threshold=0.5,
        output_root=tmp_path, runner=failing_runner,
    )
    comparison = list(csv.DictReader((experiment / "comparison.csv").open()))
    failures = json.loads((experiment / "failures.json").read_text())
    random_summary = list(csv.DictReader((experiment / "random_seed_summary.csv").open()))
    assert len(comparison) == 2
    assert all(row["status"] == "failed" for row in comparison)
    assert len(failures) == 2
    assert random_summary == []
