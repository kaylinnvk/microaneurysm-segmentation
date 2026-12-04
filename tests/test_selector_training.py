from importlib import import_module

import numpy as np
import pytest
import torch

from src.training.train_selector import (
    load_npz_training_data,
    train_selector,
)

selector_training = import_module("src.training.train_selector")


def test_selector_training_is_deterministic():
    torch.manual_seed(7)
    features = torch.randn(40, 7)
    targets = features[:, 0]

    args = {
        "hidden_sizes": (8,),
        "epochs": 5,
        "patience": 3,
        "batch_size": 8,
        "seed": 42,
    }
    model_a, scaler_a, history_a = train_selector(
        features,
        targets,
        np.arange(0, 30),
        np.arange(30, 40),
        **args,
    )
    _model_b, scaler_b, history_b = train_selector(
        features,
        targets,
        np.arange(0, 30),
        np.arange(30, 40),
        **args,
    )

    assert history_a["train_loss"] == history_b["train_loss"]
    assert history_a["valid_loss"] == history_b["valid_loss"]
    assert torch.allclose(
        scaler_a.transform(torch.zeros(1, 7)),
        scaler_b.transform(torch.zeros(1, 7)),
    )
    assert model_a(torch.randn(3, 7)).shape == (3,)


def test_load_npz_training_data(tmp_path):
    path = tmp_path / "benefits.npz"
    np.savez(
        path,
        features=np.ones((5, 7), dtype=np.float32),
        benefits=np.arange(5, dtype=np.float32),
        train=np.array([1, 1, 1, 0, 0], dtype=bool),
        valid=np.array([0, 0, 0, 1, 1], dtype=bool),
    )

    features, targets, train_indices, valid_indices = (
        load_npz_training_data(path)
    )

    assert features.shape == (5, 7)
    assert targets.shape == (5,)
    assert train_indices.tolist() == [0, 1, 2]
    assert valid_indices.tolist() == [3, 4]


def test_selector_training_resumes_from_last_complete_epoch(
    tmp_path,
    monkeypatch,
):
    features = torch.randn(40, 7)
    targets = features[:, 0]
    train_indices = np.arange(0, 30)
    valid_indices = np.arange(30, 40)
    settings = {
        "hidden_sizes": (8,),
        "epochs": 4,
        "patience": 3,
        "batch_size": 8,
        "seed": 42,
        "checkpoint_dir": tmp_path,
    }

    original_save = selector_training._atomic_torch_save

    def interrupt_after_first_epoch(path, payload):
        original_save(path, payload)
        if path.name == "last.pt" and payload["epoch"] == 1:
            raise RuntimeError("simulated interruption after checkpoint")

    monkeypatch.setattr(
        selector_training,
        "_atomic_torch_save",
        interrupt_after_first_epoch,
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_selector(
            features,
            targets,
            train_indices,
            valid_indices,
            **settings,
        )

    last_path = tmp_path / "last.pt"
    assert last_path.is_file()
    checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 1
    monkeypatch.setattr(selector_training, "_atomic_torch_save", original_save)

    expected_model, expected_scaler, expected_history = train_selector(
        features,
        targets,
        train_indices,
        valid_indices,
        **{key: value for key, value in settings.items() if key != "checkpoint_dir"},
    )
    best_path = tmp_path / "best.pt"

    resumed_model, resumed_scaler, resumed_history = train_selector(
        features,
        targets,
        train_indices,
        valid_indices,
        **settings,
        resume_from=last_path,
    )

    assert best_path.is_file()
    assert resumed_history == expected_history
    assert torch.allclose(
        expected_model(torch.zeros(2, 7)),
        resumed_model(torch.zeros(2, 7)),
    )
    assert torch.allclose(
        expected_scaler.transform(torch.zeros(1, 7)),
        resumed_scaler.transform(torch.zeros(1, 7)),
    )


def test_selector_resume_rejects_changed_training_data(tmp_path):
    features = torch.randn(20, 7)
    targets = features[:, 0]
    train_indices = np.arange(0, 15)
    valid_indices = np.arange(15, 20)
    settings = {
        "hidden_sizes": (4,),
        "epochs": 2,
        "patience": 2,
        "batch_size": 5,
        "checkpoint_dir": tmp_path,
    }
    train_selector(features, targets, train_indices, valid_indices, **settings)

    changed_features = features.clone()
    changed_features[0, 0] += 1
    with pytest.raises(ValueError, match="does not match"):
        train_selector(
            changed_features,
            targets,
            train_indices,
            valid_indices,
            **settings,
            resume_from=tmp_path / "last.pt",
        )
