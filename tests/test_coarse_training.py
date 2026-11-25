"""Coarse training checks using synthetic data and temporary files."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from src.data_processing.augmentation import get_augmentation
from src.training import train_coarse_unet as trainer
from src.models.coarse_unet import CoarseUNet
from src.training.coarse_io import (
    atomic_save,
    determinism_settings,
    enable_strict_determinism,
    prepare_run,
    restore_rng,
    rng_state,
    seed_all,
    tensor_fingerprint,
)
from src.training.coarse_loss import masked_loss
from src.training.train_coarse_unet import make_loader


def test_padding_does_not_affect_loss_or_gradients():
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, 0, 0, 0] = 1

    valid = torch.ones_like(logits)
    valid[:, :, 2:] = 0
    loss = masked_loss(logits, target, valid)

    changed = logits.detach().clone()
    changed[:, :, 2:] = 20
    changed_target = target.clone()
    changed_target[:, :, 2:] = 1

    torch.testing.assert_close(
        loss, masked_loss(changed, changed_target, valid)
    )
    torch.testing.assert_close(
        loss,
        masked_loss(
            logits[:, :, :2],
            target[:, :, :2],
            valid[:, :, :2],
        ),
    )

    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[:, :, 2:]) == 0
    assert torch.count_nonzero(logits.grad[:, :, :2]) > 0


def test_positive_weight_only_changes_positive_bce():
    logits = torch.zeros(1, 1, 2, 2)
    valid = torch.ones_like(logits)

    positive = torch.ones_like(logits)
    assert (
        masked_loss(logits, positive, valid, 100)
        > masked_loss(logits, positive, valid, 1)
    )

    negative = torch.zeros_like(logits)
    torch.testing.assert_close(
        masked_loss(logits, negative, valid, 100),
        masked_loss(logits, negative, valid, 1),
    )


def test_model_shape_and_gradients():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    try:
        model = CoarseUNet()
        logits = model(torch.rand(1, 3, 33, 35))
        assert logits.shape == (1, 1, 33, 35)

        target = torch.zeros_like(logits)
        target[:, :, 10:12, 10:12] = 1

        loss = masked_loss(
            logits, target, torch.ones_like(logits)
        )
        assert torch.isfinite(loss)
        loss.backward()

        assert all(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
    finally:
        torch.set_num_threads(previous_threads)


def test_checkpoint_restores_next_optimizer_update():
    seed_all(42)
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3
    )

    def step(network, optim):
        inputs = torch.rand(4, 3)
        optim.zero_grad(set_to_none=True)
        network(inputs).square().mean().backward()
        optim.step()

    step(model, optimizer)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "last.pt"
        atomic_save(
            path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": rng_state(),
            },
        )

        step(model, optimizer)
        expected = {
            key: value.clone()
            for key, value in model.state_dict().items()
        }

        resumed = torch.nn.Linear(3, 1)
        resumed_optimizer = torch.optim.AdamW(
            resumed.parameters(), lr=1e-3
        )

        saved = torch.load(
            path, map_location="cpu", weights_only=False
        )
        resumed.load_state_dict(saved["model"])
        resumed_optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])

        step(resumed, resumed_optimizer)

        for key, value in resumed.state_dict().items():
            torch.testing.assert_close(
                value, expected[key], rtol=0, atol=0
            )


class IndexDataset(Dataset):
    transform = None

    def __len__(self):
        return 17

    def __getitem__(self, index):
        return index


class AugmentedBatchDataset(Dataset):
    def __init__(self):
        self.transform = get_augmentation("train", photometric=False)

    def __len__(self):
        return 6

    def __getitem__(self, index):
        image = np.arange(16, dtype=np.uint8).reshape(4, 4) + index
        targets = self.transform(
            image=np.stack((image, image, image), axis=-1),
            mask=(image > 5).astype(np.uint8),
            valid_mask=(image > 1).astype(np.uint8),
        )
        return {
            "image_id": str(index),
            "image": torch.from_numpy(targets["image"].transpose(2, 0, 1).copy()).float(),
            "mask": torch.from_numpy(targets["mask"][None].copy()).float(),
            "valid_mask": torch.from_numpy(targets["valid_mask"][None].copy()).float(),
        }


def test_diagnostics_do_not_change_two_worker_batch_stream(tmp_path):
    settings = {
        "seed": 42, "batch_size": 2, "workers": 2, "device": "cpu",
        "amp": False, "positive_weight": 100, "max_batches": None,
    }
    device = torch.device("cpu")
    keys = ("image", "mask", "valid_mask")

    def run(path):
        seed_all(42)
        model = torch.nn.Conv2d(3, 1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        loader = make_loader(AugmentedBatchDataset(), settings, 1, training=True)
        batches = []

        class ObserveLoader:
            def __len__(self):
                return len(loader)

            def __iter__(self):
                for batch in loader:
                    batches.append((batch["image_id"], {
                        key: tensor_fingerprint({key: batch[key]}) for key in keys
                    }))
                    yield batch

        trainer.run_epoch(
            model, ObserveLoader(), device, optimizer, scaler, settings,
            diagnostic_path=path, diagnostic_batches=2, epoch=1,
        )
        return batches, model.state_dict()

    path = tmp_path / "diagnostics.jsonl"
    control, expected_weights = run(None)
    observed, actual_weights = run(path)
    assert control == observed and len(observed) == 3
    torch.testing.assert_close(actual_weights, expected_weights, rtol=0, atol=0)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["image_ids"], row["sha256"]) for row in records] == control[:2]


def test_epoch_order_is_repeatable_after_restart():
    settings = {
        "seed": 42,
        "batch_size": 2,
        "workers": 0,
        "device": "cpu",
    }

    def order(epoch):
        loader = make_loader(
            IndexDataset(), settings, epoch, training=True
        )
        return torch.cat(list(loader)).tolist()

    first = order(1)
    second = order(2)

    assert second == order(2)
    assert first != second
    assert sorted(second) == list(range(17))


def test_coarse_defaults():
    args = trainer.parse_args([])
    assert (args.augmentation, args.scheduler, args.batch_size) == ("none", "none", 2)
    assert args.positive_weight == 100
    assert not args.no_amp
    assert args.diagnostic_batches == 0
    assert not args.deterministic
    assert args.seed is None


def test_seed_cli_accepts_zero_and_rejects_values_outside_torch_range():
    assert trainer.parse_args(["--seed", "0"]).seed == 0
    for invalid in (-(2**63) - 1, 2**64):
        with pytest.raises(SystemExit):
            trainer.parse_args(["--seed", str(invalid)])


@pytest.fixture
def restore_determinism_flags():
    previous = determinism_settings()
    yield
    torch.use_deterministic_algorithms(
        previous["deterministic_algorithms"],
        warn_only=previous["deterministic_warn_only"],
    )
    torch.backends.cudnn.deterministic = previous["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = previous["cudnn_benchmark"]


def test_strict_determinism_rejects_invalid_cuda_workspace(monkeypatch):
    before = determinism_settings()
    for value in (None, "invalid"):
        if value is None:
            monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
        else:
            monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
        with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG.*before starting Python"):
            enable_strict_determinism(torch.device("cuda"))
        assert determinism_settings() == {**before, "CUBLAS_WORKSPACE_CONFIG": value}


@pytest.mark.parametrize("workspace", [":4096:8", ":16:8"])
def test_strict_determinism_errors_on_unsupported_operation(
    monkeypatch, restore_determinism_flags, workspace,
):
    # Checking CUDA configuration and setting the flags needs no GPU.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", workspace)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = True
    enable_strict_determinism(torch.device("cuda"))
    assert determinism_settings() == {
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "CUBLAS_WORKSPACE_CONFIG": workspace,
    }
    with pytest.raises(RuntimeError, match="put_.*deterministic"):
        torch.zeros(2).put_(torch.tensor([0]), torch.ones(1))


def test_tensor_fingerprint_is_stable_and_includes_tensor_metadata():
    values = torch.arange(6).reshape(2, 3).T
    baseline = tensor_fingerprint({"values": values, "count": torch.tensor(1)})
    assert baseline == tensor_fingerprint({
        "count": torch.tensor(1), "values": values.contiguous(),
    })
    for changed in (values + 1, values.reshape(2, 3), values.float()):
        assert baseline != tensor_fingerprint({"values": changed, "count": torch.tensor(1)})


@pytest.mark.parametrize(("monitor", "mode", "trainer_hash", "io_hash"), [
    (
        "valid_resized_dice", "max",
        "500bed27f0271522cb4218b80c6864c47d5fdb51a8c6468e5be473b7243dc7f0",
        "669828856955ac2004682d3bb7f874835ac3c32e772ef7a841f7ea10f3cab941",
    ),
    (
        "valid_loss", "min",
        "50f5746f8c10f9657f5908302566ca98662f6c7d75d09c52dfbf0a54e46c96da",
        "3b07f50c6996fd9d360ae5bebdc31ff16cfc7ee1652c4b03a41a1371cea73bbc",
    ),
    (
        "valid_loss", "min",
        "fc89f802fc37c22766a576bae12da4eb7c0334d2574e9407e00f7d2f8918a0f0",
        "af63ac8bab5c3ae0ee138a20e9c1253de1c297408b9e1eb801fcceda1a2f834d",
    ),
])
def test_previous_format_4_checkpoint_keeps_policy(tmp_path, monitor, mode, trainer_hash, io_hash):
    previous_hashes = {
        "src/training/train_coarse_unet.py": trainer_hash,
        "src/training/coarse_io.py": io_hash,
        "configs/experiment.yaml": "same-config",
    }
    old_settings = {
        "format_version": 4,
        "epochs": 50,
        "seed": 42,
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "monitor": monitor,
            "options": {
                "mode": mode, "factor": 0.5, "patience": 5, "threshold": 0.0,
                "threshold_mode": "abs", "min_lr": 1e-6,
            },
        },
        "source_hashes": previous_hashes,
    }
    current_hashes = {
        **previous_hashes,
        "src/training/train_coarse_unet.py": "current-trainer",
        "src/training/coarse_io.py": "current-io",
    }
    current = {**old_settings, "source_hashes": current_hashes}
    path = tmp_path / "last.pt"
    state = {"mode": mode, "best": 0.3, "num_bad_epochs": 4}
    atomic_save(path, {"settings": old_settings, "epoch": 15, "scheduler": state})
    _, saved = prepare_run(tmp_path, "outputs", current, path)
    assert saved["settings"] == old_settings
    assert saved["scheduler"] == state

    current_hashes["configs/experiment.yaml"] = "changed-config"
    with pytest.raises(ValueError, match="same code and settings"):
        prepare_run(tmp_path, "outputs", current, path)


def test_amp_overflow_skips_update_and_resets_growth_counter():
    model = torch.nn.Conv2d(1, 1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=2)
    fail = iter([False, True, False])
    model.weight.register_hook(
        lambda grad: torch.full_like(grad, float("inf")) if next(fail) else grad
    )
    ones = torch.ones(1, 1, 2, 2)
    batch = {"image": ones, "mask": ones, "valid_mask": ones}
    stats = trainer.run_epoch(
        model, [batch] * 3, torch.device("cpu"), optimizer, scaler,
        {"amp": True, "positive_weight": 100, "max_batches": None},
    )
    assert stats["optimizer_updates"] == 2 and stats["skipped_updates"] == 1
    assert optimizer.state[model.weight]["step"].item() == 2
    assert scaler.get_scale() == 4


def test_resized_dice_pools_only_valid_pixels():
    logits = torch.tensor([[[[1., 1., 1.]]], [[[-1., -1., 1.]]]])
    batch = {
        "image": logits,
        "mask": torch.tensor([[[[1., 0., 1.]]], [[[1., 1., 1.]]]]),
        "valid_mask": torch.tensor([[[[1., 1., 0.]]], [[[1., 1., 0.]]]]),
    }
    stats = trainer.run_epoch(
        torch.nn.Identity(), [batch], torch.device("cpu"), None, None,
        {"amp": False, "positive_weight": 100, "max_batches": None},
    )
    assert stats["resized_dice"] == 2 / 5


@pytest.mark.parametrize(
    ("augmentation", "policy"),
    [("none", "none"), ("none", "plateau"), ("geometric", "plateau"),
     ("geometric", "plateau-loss")],
)
def test_run_resumes_at_plateau(
    tmp_path, monkeypatch, restore_determinism_flags, augmentation, policy,
):
    # One tiny, padded sample per split. Keep logits below zero for a stable
    # validation Dice while AdamW continues to update trainable parameters.
    config = tmp_path / "configs"
    config.mkdir()
    (config / "data.yaml").write_text("preprocessing: {image_size: [8, 8]}")
    (config / "experiment.yaml").write_text(
        "experiment: {seed: 42}\ntraining: {epochs: 9, learning_rate: 0.0001}\n"
        "runtime: {device: cpu, num_workers: 0}\noutput: {directory: outputs}\n"
    )
    manifests = tmp_path / "data/splits/ddr"
    manifests.mkdir(parents=True)
    for split in ("train", "valid"):
        mask = np.zeros((4, 8), dtype=np.uint8)
        mask[1, 1 if split == "train" else 3] = 255
        rgb = np.stack((mask, np.roll(mask, 1, axis=1), np.roll(mask, 1, axis=0)), axis=-1)
        Image.fromarray(rgb).save(tmp_path / f"{split}.png")
        Image.fromarray(mask).save(tmp_path / f"{split}_mask.png")
        with (manifests / f"{split}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "image_path", "mask_path"])
            writer.writerow([split, f"{split}.png", f"{split}_mask.png"])

    def small_model(**kwargs):
        # A spatial kernel makes the gradient depend on the sampled orientation.
        model = torch.nn.Conv2d(3, 1, 3, padding=1)
        torch.nn.init.constant_(model.bias, -4)
        return model

    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    monkeypatch.setattr(trainer, "CoarseUNet", small_model)
    monkeypatch.setattr(trainer, "fingerprints", lambda root: {})
    options = ["--scheduler", policy, "--augmentation", augmentation]
    diagnostics = augmentation == "geometric" and policy == "plateau"
    if diagnostics:
        options.extend(["--deterministic", "--seed", "123"])

    if policy == "plateau-loss":
        make_loader, run_epoch = trainer.make_loader, trainer.run_epoch
        epoch_number = 0

        def track_epoch(dataset, settings, epoch, training):
            nonlocal epoch_number
            epoch_number = epoch
            return make_loader(dataset, settings, epoch, training)

        def controlled_validation(model, loader, device, optimizer, scaler, settings, **kwargs):
            stats = run_epoch(model, loader, device, optimizer, scaler, settings, **kwargs)
            if optimizer is None:
                stats["loss"] = 1.0 if epoch_number == 1 else 0.9
                stats["resized_dice"] = 0.25 if epoch_number == 3 else 0.0
            return stats

        monkeypatch.setattr(trainer, "make_loader", track_epoch)
        monkeypatch.setattr(trainer, "run_epoch", controlled_validation)

    best_dice_epoch = 3 if policy == "plateau-loss" else 1

    def run(*args):
        trainer.main(trainer.parse_args([*options, *args]))

    def load(run_name, filename="last.pt"):
        return torch.load(tmp_path / run_name / filename, weights_only=False)

    diagnostic_args = ["--diagnostic-batches", "1"] if diagnostics else []
    run("--output-dir", "complete", *diagnostic_args)
    path = str(tmp_path / "interrupted/last.pt")
    with monkeypatch.context() as patch:
        def interrupt_publish(directory, saved):
            raise OSError("Interrupted after last.pt")

        patch.setattr(trainer, "publish_epoch", interrupt_publish)
        with pytest.raises(OSError, match="Interrupted after last.pt"):
            run("--epochs", "4", "--output-dir", "interrupted")
    assert not (tmp_path / "interrupted/best_dice.pt").exists()
    run("--epochs", "4", "--resume", path)
    assert load("interrupted", "best_dice.pt")["epoch"] == best_dice_epoch
    with pytest.raises(ValueError, match="same code and settings"):
        incompatible = "plateau" if policy != "plateau" else "plateau-loss"
        run("--resume", path, "--scheduler", incompatible)
    if augmentation == "geometric":
        with pytest.raises(ValueError, match="same code and settings"):
            run("--resume", path, "--augmentation", "none")
    with pytest.raises(FileExistsError):
        run("--output-dir", "interrupted")
    with pytest.raises(ValueError, match="Resume seed mismatch"):
        run("--resume", path, "--seed", "2026")
    run("--resume", path)

    expected, resumed = load("complete"), load("interrupted")
    effective_seed = 123 if diagnostics else 42
    assert expected["settings"]["seed"] == resumed["settings"]["seed"] == effective_seed
    run_settings = yaml.safe_load((tmp_path / "complete/settings.yaml").read_text())
    assert run_settings["seed"] == effective_seed
    assert resumed["scheduler"] == expected["scheduler"]
    assert resumed["scaler"] == expected["scaler"]
    torch.testing.assert_close(resumed["optimizer"], expected["optimizer"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["model"], expected["model"], rtol=0, atol=0)
    assert not (tmp_path / "interrupted/diagnostics.jsonl").exists()
    if diagnostics:
        with (tmp_path / "complete/diagnostics.jsonl").open(encoding="utf-8") as handle:
            start, first_batch, first_epoch, *remaining = map(json.loads, handle)
        assert start["event"] == "start"
        assert len(start["initial_model_sha256"]) == 64
        assert start["runtime"]["device"] == "cpu"
        assert start["deterministic_requested"]
        assert start["seed"] == effective_seed
        assert expected["settings"]["determinism"]["deterministic_algorithms"]
        for key, value in expected["settings"]["determinism"].items():
            assert start["runtime"][key] == value
        assert first_batch["image_ids"] == ["train"]
        assert set(first_batch["sha256"]) == {"image", "mask", "valid_mask"}
        assert first_batch["epoch"] == first_batch["batch"] == 1
        assert first_batch["skipped_update"] is False
        assert first_batch["loss"] == first_epoch["train_loss"]
        assert first_epoch["learning_rate"] == first_epoch["next_learning_rate"] == 1e-4
        assert len(remaining) == 16
        before, after = expected["rng_state"], resumed["rng_state"]
        assert before["python"] == after["python"]
        assert before["numpy"][0] == after["numpy"][0]
        np.testing.assert_array_equal(before["numpy"][1], after["numpy"][1])
        assert before["numpy"][2:] == after["numpy"][2:]
        assert torch.equal(before["cpu"], after["cpu"])
    else:
        assert "determinism" not in expected["settings"]
    assert load("interrupted", "best_dice.pt")["epoch"] == best_dice_epoch
    if policy == "plateau-loss":
        assert resumed["settings"]["scheduler"]["monitor"] == "valid_loss"
        assert resumed["scheduler"]["mode"] == "min"
        assert resumed["scheduler"]["best"] == 0.9
        assert load("interrupted", "best.pt")["epoch"] == 2
    elif policy == "plateau":
        assert resumed["settings"]["scheduler"]["monitor"] == "valid_resized_dice"
        assert resumed["scheduler"]["mode"] == "max"
    else:
        assert resumed["settings"]["scheduler"] is resumed["scheduler"] is None

    reductions = {"none": 9, "plateau": 7, "plateau-loss": 8}
    last_initial_epoch = reductions[policy]
    used = [1e-4] * last_initial_epoch + [5e-5] * (9 - last_initial_epoch)
    next_rates = used[1:] + [used[-1]]
    for result in (expected, resumed):
        rows = result["history"]
        assert [row["learning_rate"] for row in rows] == used
        assert [row["next_learning_rate"] for row in rows] == next_rates
        assert all(row["train_optimizer_updates"] == 1 for row in rows)
