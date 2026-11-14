import pytest
import torch
from torch import nn

from src.inference.patch_inference import predict_patches, reconstruct_probability_map


class IdentityLogit(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x[:, :1] * 20 - 10 + self.anchor * 0


def test_patch_predictions_preserve_order_and_coordinates():
    patches = torch.zeros(3, 3, 8, 8)
    patches[0, 0] = 1
    patches[1, 0] = 0.5
    coords = [(4, 3), (0, 0), (8, 2)]
    probs, returned = predict_patches(IdentityLogit(), patches, coords, batch_size=2)
    assert returned == coords
    assert probs.shape == (3, 1, 8, 8)
    assert probs[0].mean() > probs[1].mean()


def test_full_image_reconstruction_covers_edges():
    image = torch.ones(3, 21, 29)
    result = reconstruct_probability_map(IdentityLogit(), image, 16, 8, 2)
    assert result.shape == (1, 21, 29)
    assert torch.all(result > 0.99)


class MixedStateModel(IdentityLogit):
    def __init__(self, fail=False):
        super().__init__()
        self.dropout = nn.Dropout()
        self.dropout.eval()
        self.fail = fail

    def forward(self, x):
        if self.fail:
            raise RuntimeError("inference failed")
        return super().forward(x)


@pytest.mark.parametrize("fail", [False, True])
def test_predict_restores_all_module_training_states(fail):
    model = MixedStateModel(fail=fail)
    assert model.training and not model.dropout.training
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            predict_patches(model, torch.zeros(1, 3, 8, 8), [(2, 4)])
    else:
        predict_patches(model, torch.zeros(1, 3, 8, 8), [(2, 4)])
    assert model.training and not model.dropout.training


@pytest.mark.parametrize("coordinate", [
    (1.5, 2), (float("nan"), 2), (1, float("inf")), (float("-inf"), 2),
])
def test_predict_rejects_invalid_coordinates(coordinate):
    with pytest.raises(ValueError, match="Coordinates"):
        predict_patches(IdentityLogit(), torch.zeros(1, 3, 8, 8), [coordinate])


def test_predict_preserves_integer_coordinates():
    coords = [(3, 4)]
    _, returned = predict_patches(IdentityLogit(), torch.zeros(1, 3, 8, 8), coords)
    assert returned == coords
