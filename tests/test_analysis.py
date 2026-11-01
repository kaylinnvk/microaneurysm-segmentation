"""Tests for annotation-preservation analysis."""

import numpy as np
from PIL import Image

from src.data_processing.analysis import count_preserved_components


def test_no_resize_preserves_all_components():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:15, 10:15] = 255
    mask[50:55, 50:55] = 255

    result = count_preserved_components(
        Image.fromarray(mask), (100, 100)
    )

    assert result["original_regions"] == 2
    assert result["preserved_regions"] == 2
    assert result["lost_regions"] == 0


def test_empty_mask():
    mask = Image.fromarray(
        np.zeros((100, 100), dtype=np.uint8)
    )

    result = count_preserved_components(mask, (50, 50))

    assert result["original_regions"] == 0
    assert result["preserved_regions"] == 0
    assert result["lost_regions"] == 0


def test_small_component_can_disappear():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[0, 0] = 1

    result = count_preserved_components(
        Image.fromarray(mask), (10, 10)
    )

    assert result["original_regions"] == 1
    assert result["preserved_regions"] == 0


def test_preserved_count_cannot_exceed_original():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:15, 10:15] = 1
    mask[60:65, 60:65] = 1

    result = count_preserved_components(
        Image.fromarray(mask), (40, 40)
    )

    assert (
        0 <= result["preserved_regions"]
        <= result["original_regions"]
    )
