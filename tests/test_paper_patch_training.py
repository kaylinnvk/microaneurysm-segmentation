import csv
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from src.data_processing import datasets
from src.models.paper_patch_unet import PaperPatchUNet
from src.training import train_paper_patch_unet as paper


@pytest.fixture
def data_root(tmp_path):
    directory = tmp_path / "data" / "splits" / "ddr"
    directory.mkdir(parents=True)
    for split, names in (("train", ("train_positive", "train_empty")), ("valid", ("valid",))):
        with (directory / f"{split}.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "image_path", "mask_path"])
            for name in names:
                image_name = f"{name}_rgb.png"
                mask_name = f"{name}_ma.png"
                Image.new("RGB", (64, 64)).save(tmp_path / image_name)
                mask = np.zeros((64, 64), dtype=np.uint8)
                if name.endswith("positive"):
                    mask[8, 12] = 255
                Image.fromarray(mask).save(tmp_path / mask_name)
                writer.writerow([name, image_name, mask_name])
    return tmp_path


def test_encode_paper_targets_preserves_binary_values_and_spatial_positions():
    mask = torch.zeros(2, 1, 3, 5)
    mask[0, 0, 1, 4] = mask[1, 0, 2, 0] = 1
    original = mask.clone()
    target = paper.encode_paper_targets(mask)

    assert target.shape == (2, 3, 3, 5)
    assert target.dtype == torch.float32 and target.device == mask.device
    assert torch.equal(target[:, 1:2], original)
    assert torch.count_nonzero(target[:, (0, 2)]) == 0
    assert set(target.unique().tolist()) == {0, 1}
    target.zero_()
    assert torch.equal(mask, original)


def test_loaders_keep_all_nine_patches_and_image_level_splits(data_root, monkeypatch):
    def unexpected_sampler(*args, **kwargs):
        pytest.fail("Grid indexing must not invoke annotation-dependent sampling")

    monkeypatch.setattr(datasets, "sample_training_coordinates", unexpected_sampler)
    cfg = paper.TrainingConfig(data_root=str(data_root), batch_size=4)
    train, valid = paper.build_loaders(cfg, torch.Generator().manual_seed(42))
    assert isinstance(train.sampler, RandomSampler) and not train.sampler.replacement
    assert isinstance(valid.sampler, SequentialSampler)
    origins = [(x, y) for y in (0, 256, 512) for x in (0, 256, 512)]
    for loader, expected_ids in ((train, {"train_positive", "train_empty"}), (valid, {"valid"})):
        ds = loader.dataset
        assert ds.preprocessing == "paper" and ds.paper_canvas_size == 768
        assert ds.patch_size == 256 and ds.sampling == "grid"
        assert ds.min_retina_coverage == 0.0 and ds.transform is None
        assert not ds.cache and not ds.patch_cache_enabled and not loader.drop_last
        assert len(ds) == 9 * len(expected_ids)
        by_id = {image_id: [] for image_id in expected_ids}
        for batch in loader:
            for image_id, coordinate, mask in zip(batch["image_id"], batch["coordinate"], batch["mask"]):
                by_id[image_id].append(tuple(coordinate.tolist()))
                if image_id in {"train_empty", "valid"}:
                    assert torch.count_nonzero(mask) == 0
        for image_id in expected_ids:
            assert sorted(by_id[image_id]) == sorted(origins)
        if loader is valid:
            assert by_id["valid"] == origins


def test_loader_rejects_cross_split_source_image(data_root):
    manifest = data_root / "data" / "splits" / "ddr" / "valid.csv"
    manifest.write_text(
        "image_id,image_path,mask_path\nvalid,train_empty_rgb.png,valid_ma.png\n",
        encoding="utf-8",
    )
    cfg = paper.TrainingConfig(data_root=str(data_root))
    with pytest.raises(ValueError, match="split leakage"):
        paper.build_loaders(cfg, torch.Generator())


def test_validation_mse_uses_all_channels_without_another_sigmoid():
    class Probabilities(nn.Module):
        def forward(self, image):
            assert not self.training and not torch.is_grad_enabled()
            return image

    image = torch.tensor([0.25, 0.75, 0.50]).reshape(1, 3, 1, 1)
    batches = [
        {"image": image.repeat(2, 1, 1, 1), "mask": torch.ones(2, 1, 1, 1)},
        {"image": image, "mask": torch.zeros(1, 1, 1, 1)},
    ]
    assert paper.run_epoch(Probabilities(), batches, nn.MSELoss(), "cpu") == pytest.approx(
        (2 * (0.25**2 + 0.25**2 + 0.50**2) + (0.25**2 + 0.75**2 + 0.50**2)) / 9
    )


def test_paper_model_backward_and_adam_update_are_finite():
    model = PaperPatchUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, **paper.ADAM_SETTINGS)
    initial = model.output.weight.detach().clone()
    batch = {"image": torch.rand(1, 3, 256, 256), "mask": torch.zeros(1, 1, 256, 256)}
    loss = paper.run_epoch(model, [batch], nn.MSELoss(), "cpu", optimizer)
    assert 0 < loss < 1
    assert not torch.equal(initial, model.output.weight)
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.fixture
def synthetic_training(monkeypatch, data_root):
    def model():
        return nn.Sequential(nn.Conv2d(3, 3, 1), nn.Dropout(0.25), nn.Sigmoid())

    def loaders(config, generator):
        samples = [
            {"image": torch.full((3, 2, 2), i / 9), "mask": torch.full((1, 2, 2), float(i % 2))}
            for i in range(9)
        ]
        return (
            DataLoader(samples, batch_size=config.batch_size, shuffle=True, generator=generator),
            DataLoader(samples, batch_size=config.batch_size),
        )

    monkeypatch.setattr(paper, "PaperPatchUNet", model)
    monkeypatch.setattr(paper, "build_loaders", loaders)
    return paper.TrainingConfig(
        data_root=str(data_root), output_root=str(data_root / "runs"), device="cpu",
    )


def test_scheduler_stopping_and_best_checkpoint_track_validation(synthetic_training, monkeypatch):
    scores = iter((0.40, 0.30, 0.29, 0.31, 0.32))
    run_epoch = paper.run_epoch

    def scripted_validation(model, loader, criterion, device, optimizer=None):
        return next(scores) if optimizer is None else run_epoch(model, loader, criterion, device, optimizer)

    monkeypatch.setattr(paper, "run_epoch", scripted_validation)
    config = replace(
        synthetic_training, max_epochs=10, scheduler_patience=1,
        early_stopping_patience=3, min_delta=0.02,
    )
    directory = paper.train(config)
    best = torch.load(directory / "best_model.pt", weights_only=True)
    last = torch.load(directory / "last_checkpoint.pt", weights_only=True)

    assert best["epoch"] == 3 and best["best_validation_loss"] == 0.29
    assert last["epoch"] == 5 and last["validation_progress"]["stopped"]
    assert last["history"][-1]["learning_rate"] == 5e-5
    assert last["history"][-1]["best_validation_loss"] == 0.29
    with (directory / "training_history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [float(row["validation_mse"]) for row in rows] == [0.40, 0.30, 0.29, 0.31, 0.32]
    assert rows[-1]["early_stopped"] == "True"
    config_yaml = yaml.safe_load((directory / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert config_yaml["patch_dataset"] == paper.PATCH_SETTINGS
    assert config_yaml["optimizer"]["name"] == "Adam"


def test_resume_restores_random_order_optimizer_and_history_in_new_run(synthetic_training, monkeypatch):
    run_epoch = paper.run_epoch

    def tied_validation(model, loader, criterion, device, optimizer=None):
        mse = run_epoch(model, loader, criterion, device, optimizer)
        return 0.5 if optimizer is None else mse

    monkeypatch.setattr(paper, "run_epoch", tied_validation)
    full_config = replace(synthetic_training, max_epochs=3)
    uninterrupted = paper.train(full_config)
    first = paper.train(replace(full_config, max_epochs=1))
    checkpoint_path = first / "last_checkpoint.pt"
    original_files = {path.name: path.read_bytes() for path in first.iterdir()}

    with pytest.raises(ValueError, match="same resolved settings"):
        paper.train(replace(full_config, seed=43), resume=checkpoint_path)
    with pytest.raises(ValueError, match="last_checkpoint"):
        paper.train(full_config, resume=first / "best_model.pt")
    continued = paper.train(full_config, resume=checkpoint_path)
    assert len({first, continued, uninterrupted}) == 3
    assert {path.name: path.read_bytes() for path in first.iterdir()} == original_files
    config_yaml = yaml.safe_load((continued / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert config_yaml["resume_checkpoint"] == str(checkpoint_path.resolve())

    actual = torch.load(continued / "last_checkpoint.pt", weights_only=True)
    expected = torch.load(uninterrupted / "last_checkpoint.pt", weights_only=True)
    assert actual["epoch"] == 3
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["scheduler_state_dict"] == expected["scheduler_state_dict"]
    for left, right in zip(actual["history"], expected["history"], strict=True):
        assert {k: v for k, v in left.items() if k != "duration_seconds"} == {
            k: v for k, v in right.items() if k != "duration_seconds"
        }
    best = torch.load(continued / "best_model.pt", weights_only=True)
    assert best["epoch"] == expected["validation_progress"]["best_epoch"] == 1
    assert best["best_validation_loss"] == expected["best_validation_loss"]
