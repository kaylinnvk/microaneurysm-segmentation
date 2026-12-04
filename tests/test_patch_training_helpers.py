import random

import numpy as np
import pytest
import torch

from src.models.patch_unet import PatchUNet
from src.training.checkpoints import (
    checkpoint_preprocessing,
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_roundtrip(tmp_path):
    model = PatchUNet(channels=(8, 16))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, optimizer, 3, {"seed": 42}, {"dice": 0.2}, 0.2)
    clone = PatchUNet(channels=(8, 16))
    clone_optimizer = torch.optim.AdamW(clone.parameters())
    saved = load_checkpoint(path, clone, clone_optimizer)
    assert saved["epoch"] == 3
    assert saved["best_full_image_dice"] == 0.2
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), clone.parameters()))


def test_checkpoint_restores_scaler_state(tmp_path):
    class FakeScaler:
        def __init__(self, value):
            self.value = value

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state):
            self.value = state["value"]

    model = PatchUNet(channels=(8, 16))
    path = tmp_path / "amp.pt"
    save_checkpoint(path, model, None, 3, {}, {}, scaler=FakeScaler(128))

    scaler = FakeScaler(1)
    load_checkpoint(path, PatchUNet(channels=(8, 16)), scaler=scaler)

    assert scaler.value == 128


def test_checkpoint_restores_all_rng_states_and_loader_generator(tmp_path):
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    model = PatchUNet(channels=(8, 16))
    optimizer = torch.optim.AdamW(model.parameters())
    generator = torch.Generator().manual_seed(17)
    path = tmp_path / "rng.pt"
    save_checkpoint(path, model, optimizer, 2, {}, {}, generator=generator)
    expected = (random.random(), np.random.random(), torch.rand(1), torch.rand(1, generator=generator))

    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    generator.manual_seed(99)
    load_checkpoint(path, model, optimizer, generator=generator)
    actual = (random.random(), np.random.random(), torch.rand(1), torch.rand(1, generator=generator))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    assert torch.equal(actual[3], expected[3])


def test_old_checkpoint_without_rng_metadata_loads(tmp_path):
    model = PatchUNet(channels=(8, 16))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "old.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 4}, path)
    checkpoint = load_checkpoint(path, model, optimizer)
    assert checkpoint["epoch"] == 4


def test_checkpoint_preprocessing_defaults_to_baseline_and_validates_resume(tmp_path):
    model = PatchUNet(channels=(8, 16))
    path = tmp_path / "paper.pt"
    save_checkpoint(
        path, model, None, 1, {"preprocessing": "paper"}, {},
    )
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint_preprocessing(checkpoint) == "paper"
    with pytest.raises(ValueError, match="preprocessing mismatch"):
        load_checkpoint(path, PatchUNet(channels=(8, 16)),
                        expected_preprocessing="baseline")
    assert checkpoint_preprocessing({"config": {}}) == "baseline"
