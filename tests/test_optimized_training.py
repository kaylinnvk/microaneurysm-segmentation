import copy
import hashlib

import pytest
import torch
from torch.utils.data import DataLoader

from src.models.patch_unet import PatchUNet, WeightedBCEDiceLoss
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.training.patch_checkpoint_preflight import (
    PreflightError,
    baseline_expected_config,
    baseline_model_config,
    inspect_checkpoint,
)
from src.training.train_patch_unet import _epoch as reference_epoch
from src.training.train_patch_unet_optimized import (
    _epoch as optimized_epoch,
)
from src.training.train_patch_unet_optimized import (
    _make_loader,
    _should_run_patch_validation,
)


def test_epoch_loss_report_matches_batch_mean_without_optimizer_updates():
    torch.manual_seed(2)
    model = PatchUNet(channels=(4, 8))
    optimized_model = copy.deepcopy(model)
    criterion = WeightedBCEDiceLoss()
    loader = DataLoader([
        {"image": torch.rand(3, 16, 16), "mask": torch.zeros(1, 16, 16)},
        {"image": torch.rand(3, 16, 16), "mask": torch.ones(1, 16, 16)},
        {"image": torch.rand(3, 16, 16), "mask": torch.zeros(1, 16, 16)},
    ], batch_size=2)
    reference = reference_epoch(model, loader, criterion, "cpu")
    optimized = optimized_epoch(optimized_model, loader, criterion, "cpu")
    assert optimized == pytest.approx(reference, abs=1e-12)


def test_validation_loader_settings_are_explicit():
    dataset = [0, 1]
    loader = _make_loader(
        dataset, batch_size=2, workers=0, pin_memory=True
    )
    assert loader.num_workers == 0
    assert loader.pin_memory is True
    assert loader.persistent_workers is False


def test_patch_validation_frequency_helper():
    assert [epoch for epoch in range(1, 11)
            if _should_run_patch_validation(epoch, 5)] == [5, 10]
    assert all(_should_run_patch_validation(epoch, 1) for epoch in range(1, 6))


def _write_resume_pair(tmp_path, *, patch_validation_every=1, learning_rate=1e-4):
    model = PatchUNet(channels=(16, 32, 64, 128), norm_groups=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    config = baseline_expected_config(50, patch_validation_every)
    config["learning_rate"] = learning_rate
    latest = tmp_path / "latest.pt"
    best = tmp_path / "best.pt"
    save_checkpoint(
        latest, model, optimizer, 27, config, {"epoch": 27},
        best_full_image_dice=0.42,
        generator=torch.Generator().manual_seed(42),
    )
    save_checkpoint(
        best, model, optimizer, 25, config, {"dice": 0.42},
        best_full_image_dice=0.42,
        generator=torch.Generator().manual_seed(42),
    )
    return latest, best, model


def test_preflight_verifies_resume_epoch_architecture_rng_and_lr(tmp_path):
    latest, best, _ = _write_resume_pair(tmp_path, patch_validation_every=1)
    expected = baseline_expected_config(50, patch_validation_every=5)
    report = inspect_checkpoint(
        latest, best, expected, baseline_model_config(), device="cpu"
    )
    assert report["epoch"] == 27
    assert report["next_epoch"] == 28
    assert report["effective_learning_rates"] == [1e-4]
    assert "dataloader_generator" in report["rng_keys"]
    assert report["patch_validation_frequency_change"] == {
        "from": 1, "to": 5,
        "reason": "patch-validation logging cadence only; full-image selection is unchanged",
    }


def test_preflight_aborts_on_learning_rate_mismatch(tmp_path):
    latest, best, _ = _write_resume_pair(tmp_path)
    expected = baseline_expected_config(50, patch_validation_every=5)
    expected["learning_rate"] = 2e-4
    with pytest.raises(PreflightError, match="learning rate"):
        inspect_checkpoint(
            latest, best, expected, baseline_model_config(), device="cpu"
        )


def test_optimized_resume_loads_existing_format_without_changing_sources(tmp_path):
    latest, best, saved_model = _write_resume_pair(tmp_path)
    original_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (latest, best)
    }
    model = PatchUNet(channels=(16, 32, 64, 128), norm_groups=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(999)

    checkpoint = load_checkpoint(
        latest, model, optimizer, "cpu", generator=generator
    )

    assert checkpoint["epoch"] == 27
    assert checkpoint["epoch"] + 1 == 28
    assert all(
        torch.equal(model.state_dict()[key], value)
        for key, value in saved_model.state_dict().items()
    )
    assert optimizer.param_groups[0]["lr"] == 1e-4
    assert {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (latest, best)
    } == original_hashes
