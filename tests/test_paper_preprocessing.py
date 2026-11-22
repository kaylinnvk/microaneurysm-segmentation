import numpy as np
from PIL import Image
import torch

from src.data_processing.coordinates import coarse_to_original, original_to_coarse, restore_probability_map
from src.data_processing.patches import generate_patch_coordinates
from src.data_processing.preprocessing import paper_preprocess


def _fundus(size=400):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    import cv2
    cv2.circle(image, (size // 2, size // 2), 150, (90, 130, 50), -1)
    mask[200:205, 210:215] = 255
    return Image.fromarray(image), Image.fromarray(mask)


def test_paper_alignment_binary_and_grid():
    image, mask = _fundus()
    enhanced, transformed, fov, meta = paper_preprocess(image, mask)
    assert enhanced.size == transformed.size == fov.size == (768, 768)
    assert set(np.unique(np.asarray(transformed))).issubset({0, 255})
    assert set(np.unique(np.asarray(fov))).issubset({0, 1})
    coords = generate_patch_coordinates((768, 768), 256, 256)
    assert len(coords) == 9
    assert len(set(coords)) == 9
    x, y = original_to_coarse(212, 202, meta)
    rx, ry = coarse_to_original(x, y, meta)
    assert abs(rx - 212) < 1e-5 and abs(ry - 202) < 1e-5


def test_paper_failed_detection_is_safe():
    image = Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8))
    mask = Image.fromarray(np.zeros((20, 30), dtype=np.uint8))
    enhanced, transformed, fov, meta = paper_preprocess(image, mask, 32)
    assert meta["detection_failed"]
    assert enhanced.size == transformed.size == fov.size == (32, 32)
    restored = restore_probability_map(torch.zeros((1, 32, 32)), meta)
    assert restored.shape == (1, 20, 30)
