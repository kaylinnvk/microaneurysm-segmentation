import numpy as np
import pytest

from scripts.regenerate_oof_features import BASE_NAMES, validate_alignment, validate_base


def test_base_validation_and_fraction_tolerance():
    stored = np.zeros((2, len(BASE_NAMES)), np.float32)
    replay = stored.copy(); replay[0, 0] = 1e-4; replay[1, 4] = 5e-5
    assert len(validate_base(replay, stored)) == len(BASE_NAMES)
    replay[1, 4] = 2e-4
    with pytest.raises(ValueError, match="prob_fraction"):
        validate_base(replay, stored)


def test_alignment_rejects_fold_and_coordinate_mismatch():
    frozen = {"image_ids": np.array(["a", "a"]), "fold_ids": np.array(["f", "f"]), "coordinates": np.array([[0, 0], [1, 0]], np.int32)}
    validate_alignment(frozen, np.array([0, 1]), "a", "f", [(0, 0), (1, 0)])
    with pytest.raises(ValueError, match="coordinates"):
        validate_alignment(frozen, np.array([0, 1]), "a", "f", [(0, 0), (2, 0)])
    with pytest.raises(ValueError, match="identity"):
        validate_alignment(frozen, np.array([0, 1]), "a", "wrong", [(0, 0), (1, 0)])
