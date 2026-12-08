import pytest
import torch

from src.models.selector import (
    BenefitMLP,
    FeatureStandardizer,
    load_selector_checkpoint,
    save_selector_checkpoint,
)
from src.selection.strategies import RankNormalizedHybridSelector
from src.selection.features import FEATURE_NAMES
from src.selection.strategies import LearnedBenefitSelector, select_uncertainty


def test_benefit_mlp_shapes_and_constant_input():
    model = BenefitMLP(
        input_size=7,
        hidden_sizes=(8, 4),
        dropout=0.0,
    )
    features = torch.randn(11, 7)
    output = model(features)

    assert output.shape == (11,)
    assert torch.isfinite(output).all()


def test_feature_standardizer_uses_training_statistics():
    features = torch.tensor([
        [1.0, 10.0],
        [3.0, 14.0],
    ])
    scaler = FeatureStandardizer().fit(features)
    standardized = scaler.transform(torch.tensor([[2.0, 12.0]]))

    assert torch.allclose(standardized, torch.tensor([[0.0, 0.0]]),
                          atol=1e-6)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable",
    )),
])
def test_selector_checkpoint_round_trip(tmp_path, device):
    model = BenefitMLP(7, (8, 4), dropout=0.1)
    scaler = FeatureStandardizer().fit(torch.randn(20, 7))
    path = tmp_path / "selector.pt"

    save_selector_checkpoint(
        path,
        model,
        scaler,
        FEATURE_NAMES,
        {"seed": 42},
        {"train_loss": [1.0], "valid_loss": [0.9]},
    )
    loaded, loaded_scaler, metadata = load_selector_checkpoint(path)

    assert loaded.config == model.config
    assert metadata["feature_names"] == FEATURE_NAMES
    assert metadata["history"]["valid_loss"] == [0.9]
    assert torch.isfinite(
        loaded(loaded_scaler.transform(torch.randn(3, 7)))
    ).all()
    selector = LearnedBenefitSelector(loaded, loaded_scaler)
    probabilities = torch.full((1, 4, 4), 0.25, device=device)
    assert selector(probabilities, [(0, 0)], 4, 1) == [(0, 0)]


def test_learned_selector_returns_top_k():
    model = BenefitMLP(7, (4,))
    scaler = FeatureStandardizer().fit(torch.randn(20, 7))
    with torch.no_grad():
        model.network[-1].weight.fill_(1.0)
        model.network[-1].bias.fill_(0.0)

    probabilities = torch.zeros((1, 8, 8))
    probabilities[:, 4:8, 4:8] = 0.9
    coordinates = [(0, 0), (4, 0), (0, 4), (4, 4)]
    selector = LearnedBenefitSelector(model, scaler)

    selected = selector(probabilities, coordinates, 4, 2)

    assert len(selected) == 2
    assert len(set(selected)) == 2
    assert set(selected).issubset(set(coordinates))


def test_zero_budget_learned_selector():
    model = BenefitMLP(7, (4,))
    scaler = FeatureStandardizer().fit(torch.randn(20, 7))
    selector = LearnedBenefitSelector(model, scaler)

    assert selector(torch.zeros((1, 8, 8)),
                    [(0, 0)], 4, 0) == []


def test_rank_hybrid_endpoints_are_exact_production_selectors():
    model = BenefitMLP(7, (4,)); scaler = FeatureStandardizer().fit(torch.randn(20, 7))
    probabilities = torch.rand((1, 8, 8)); coordinates = [(0, 0), (4, 0), (0, 4), (4, 4)]
    learned = LearnedBenefitSelector(model, scaler)
    assert RankNormalizedHybridSelector(model, scaler, mlp_weight=0)(probabilities, coordinates, 4, 4) == select_uncertainty(probabilities, coordinates, 4, 4)
    assert RankNormalizedHybridSelector(model, scaler, mlp_weight=1)(probabilities, coordinates, 4, 4) == learned(probabilities, coordinates, 4, 4)


@pytest.mark.parametrize("features", [
    torch.tensor([[float("nan")] * 7]),
    torch.tensor([[float("inf")] * 7]),
])
def test_mlp_rejects_nonfinite_features(features):
    model = BenefitMLP(7, (4,))
    with pytest.raises(ValueError):
        model(features)
