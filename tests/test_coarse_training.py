"""Coarse training checks using synthetic data and temporary files."""

import tempfile
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.models.coarse_unet import CoarseUNet
from src.training.coarse_io import (
    atomic_save,
    restore_rng,
    rng_state,
    seed_all,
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