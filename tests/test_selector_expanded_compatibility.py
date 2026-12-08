import numpy as np
import pytest
import torch
from argparse import Namespace

from scripts.train_selector_variants import subset, train
from src.models.selector import BenefitMLP, FeatureStandardizer, load_selector_checkpoint, save_selector_checkpoint
from src.selection.expanded_features import feature_names
from src.selection.strategies import LearnedBenefitSelector


def synthetic(schema: str):
    names = feature_names(schema)
    rng = np.random.default_rng(7)
    features = rng.normal(size=(18, len(names))).astype("float32")
    return {"features": features, "benefits": rng.normal(size=18).astype("float32"), "train": np.array([True] * 12 + [False] * 6), "valid": np.array([False] * 12 + [True] * 6), "image_ids": np.array(["a"] * 6 + ["b"] * 6 + ["c"] * 6), "feature_names": np.asarray(names)}


@pytest.mark.parametrize(("variant", "width"), [("v4a", 10), ("v4b", 22), ("v4c", 24)])
def test_expanded_variant_subset_and_training_scaler(tmp_path, variant, width):
    data = synthetic("v4c")
    selected, schema = subset(data, variant)
    assert schema == variant and selected["features"].shape[1] == width
    train(selected, variant, 42, tmp_path / variant, epochs=1, patience=1, batch=6, dataset_hash="synthetic")
    model, scaler, metadata = load_selector_checkpoint(tmp_path / variant / "best.pt")
    assert model.config["input_size"] == width
    assert metadata["config"]["feature_schema"] == variant
    assert metadata["config"]["dataset_sha256"] == "synthetic"
    torch.testing.assert_close(scaler.mean, torch.from_numpy(selected["features"][:12]).mean(0))


def test_expanded_selector_scores_and_rejects_schema_mismatch(tmp_path):
    names = feature_names("v4a")
    model = BenefitMLP(len(names))
    scaler = FeatureStandardizer().fit(torch.randn(8, len(names)))
    path = tmp_path / "expanded.pt"
    save_selector_checkpoint(path, model, scaler, names, {"feature_schema": "v4a"}, {})
    loaded, loaded_scaler, metadata = load_selector_checkpoint(path)
    selector = LearnedBenefitSelector(loaded, loaded_scaler, metadata["feature_names"])
    probabilities = torch.zeros((1, 8, 8)); probabilities[:, 4:, 4:] = .9
    assert len(selector(probabilities, [(0, 0), (4, 4)], 4, 1)) == 1
    with pytest.raises(ValueError, match="schema"):
        LearnedBenefitSelector(loaded, loaded_scaler, feature_names("v4b"))


def test_subset_rejects_wrong_feature_order():
    data = synthetic("v4c")
    data["feature_names"] = data["feature_names"][::-1]
    with pytest.raises(ValueError, match="ordered"):
        subset(data, "v4a")


def test_cached_ranking_accepts_expanded_checkpoint():
    """The cached path scores coarse maps before touching patch predictions."""
    from scripts.compare_cached_selectors import rankings
    names = feature_names("v4c")
    model = BenefitMLP(len(names))
    scaler = FeatureStandardizer().fit(torch.randn(8, len(names)))
    learned = LearnedBenefitSelector(model, scaler, names)
    args = Namespace(selectors=["learned"], learned=learned, patch_size=4)
    record = {"candidate_coordinates": [(0, 0), (4, 4)], "coarse_probs": torch.zeros(1, 8, 8)}
    result = rankings(record, args, "synthetic")
    assert len(result[("learned", None)]) == 2
