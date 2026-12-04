from collections import Counter

import pytest
from torch.utils.data import Subset

from src.training.train_patch_unet import (
    _should_run_full_validation,
    _should_run_patch_validation,
    _stratified_subset_indices,
)


class FakePatchDataset:
    def __init__(self, image_counts):
        self.patches = [
            {"image_id": image_id}
            for image_id, count in image_counts.items()
            for _ in range(count)
        ]

    def __len__(self):
        return len(self.patches)


def _image_counts(dataset, indices):
    return Counter(dataset.patches[index]["image_id"] for index in indices)


def test_stratified_subset_has_exact_count_without_replacement():
    dataset = FakePatchDataset({"a": 40, "b": 30, "c": 20, "d": 10})
    selected = _stratified_subset_indices(dataset, sample_count=37, seed=9)
    assert len(selected) == 37
    assert len(set(selected)) == 37
    assert all(0 <= index < len(dataset) for index in selected)


def test_stratified_subset_is_deterministic_and_seed_sensitive():
    dataset = FakePatchDataset({"a": 40, "b": 30, "c": 20, "d": 10})
    first = _stratified_subset_indices(dataset, 37, 9)
    repeated = _stratified_subset_indices(dataset, 37, 9)
    other_seed = _stratified_subset_indices(dataset, 37, 10)
    assert first == repeated
    assert first != other_seed


def test_stratification_is_proportional_and_represents_each_image():
    dataset = FakePatchDataset({"a": 40, "b": 20, "c": 10, "d": 5})
    selected = _stratified_subset_indices(dataset, sample_count=30, seed=202)
    counts = _image_counts(dataset, selected)
    assert set(counts) == {"a", "b", "c", "d"}
    assert sum(counts.values()) == 30
    assert abs(counts["a"] / 30 - 40 / 75) < 0.06
    assert abs(counts["b"] / 30 - 20 / 75) < 0.06
    assert abs(counts["c"] / 30 - 10 / 75) < 0.06


def test_requested_count_smaller_than_image_count_represents_sampled_strata():
    dataset = FakePatchDataset({"a": 12, "b": 10, "c": 8, "d": 6})
    selected = _stratified_subset_indices(dataset, sample_count=2, seed=4)
    assert len(selected) == 2
    assert len(_image_counts(dataset, selected)) == 2


def test_request_larger_than_dataset_uses_all_indices():
    dataset = FakePatchDataset({"a": 3, "b": 2})
    assert _stratified_subset_indices(dataset, 20, seed=8) == list(range(5))


def test_subset_membership_and_order_remain_fixed_across_epochs():
    dataset = FakePatchDataset({"a": 40, "b": 30, "c": 20, "d": 10})
    indices = _stratified_subset_indices(dataset, 37, seed=22)
    subset = Subset(dataset, indices)
    first_epoch_indices = list(subset.indices)
    second_epoch_indices = list(subset.indices)
    assert first_epoch_indices == second_epoch_indices == indices


def test_stratified_subset_rejects_nonpositive_sample_count():
    with pytest.raises(ValueError, match="positive"):
        _stratified_subset_indices(FakePatchDataset({"a": 2}), 0, seed=1)


def test_full_validation_runs_every_five_epochs_and_at_final_epoch():
    scheduled = [
        epoch for epoch in range(1, 51)
        if _should_run_full_validation(epoch, 50, 5)
    ]
    assert scheduled == list(range(5, 51, 5))
    assert _should_run_full_validation(52, 52, 5)
    assert not _should_run_full_validation(51, 52, 5)


def test_patch_validation_can_run_at_full_image_selection_cadence():
    scheduled = [
        epoch for epoch in range(1, 51)
        if _should_run_patch_validation(epoch, 5)
    ]
    assert scheduled == list(range(5, 51, 5))
    assert all(_should_run_patch_validation(epoch, 1) for epoch in range(1, 6))
