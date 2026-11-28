import numpy as np
import torch

from src.training.train_selector import (
    load_npz_training_data,
    train_selector,
)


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
