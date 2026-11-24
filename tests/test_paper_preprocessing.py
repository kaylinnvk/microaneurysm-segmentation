import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from src.data_processing.coordinates import coarse_to_original, original_to_coarse, restore_probability_map
from src.data_processing.patches import generate_patch_coordinates
from src.data_processing.preprocessing import _largest_circle, paper_preprocess


def _fundus(size=400):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(image, (size // 2, size // 2), 150, (90, 130, 50), -1)
    mask[200:205, 210:215] = 255
    return Image.fromarray(image), Image.fromarray(mask)


@pytest.mark.parametrize("disk_radius", [110, 90])
def test_largest_circle_fits_only_the_largest_area_contour(monkeypatch, disk_radius):
    rgb = np.zeros((400, 800, 3), dtype=np.uint8)
    cv2.circle(rgb, (160, 200), disk_radius, (90, 130, 50), -1)
    # This thin rectangle has less area and a larger enclosing radius.
    cv2.rectangle(rgb, (360, 100), (740, 124), (90, 130, 50), -1)
    actual_fit = cv2.minEnclosingCircle
    fitted_bounds = []

    def record_fit(contour):
        fitted_bounds.append(cv2.boundingRect(contour))
        return actual_fit(contour)

    monkeypatch.setattr(cv2, "minEnclosingCircle", record_fit)
    circle = _largest_circle(rgb)

    assert fitted_bounds == [
        (160 - disk_radius, 200 - disk_radius, 2 * disk_radius + 1, 2 * disk_radius + 1)
    ]
    if disk_radius > 100:
        assert circle == pytest.approx((160, 200, disk_radius), abs=0.001)
    else:
        assert circle is None


@pytest.mark.parametrize("radius", [99.999, 100.0, 100.001])
def test_largest_circle_requires_radius_strictly_above_100(monkeypatch, radius):
    image, _ = _fundus()
    # OpenCV adds a small margin to fitted radii. Supply the exact boundary.
    fit = ((200.0, 200.0), radius)
    monkeypatch.setattr(cv2, "minEnclosingCircle", lambda contour: fit)

    expected = (*fit[0], radius) if radius == 100.001 else None
    assert _largest_circle(np.asarray(image)) == expected


@pytest.mark.parametrize("has_zero_area_contour", [False, True])
def test_largest_circle_skips_fitting_without_a_positive_area_contour(
    monkeypatch, has_zero_area_contour,
):
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    if has_zero_area_contour:
        rgb[16, 24] = (90, 130, 50)

    def unexpected_fit(contour):
        pytest.fail("A circle was fitted without a positive-area contour")

    monkeypatch.setattr(cv2, "minEnclosingCircle", unexpected_fit)
    assert _largest_circle(rgb) is None


def test_paper_uses_red_column_profile_when_contour_is_rejected():
    rgb = np.zeros((320, 400, 3), dtype=np.uint8)
    rgb[100:220, 60:100, 0] = 100
    rgb[100:220, 300:340, 0] = 100
    mask = Image.new("L", (400, 320))

    assert _largest_circle(rgb) is None
    _, _, _, meta = paper_preprocess(Image.fromarray(rgb), mask, canvas_size=32)

    assert not meta["detection_failed"]
    assert meta["fundus_circle"] == (199.5, 160.0, 140.0)
    assert meta["crop_box"] == (60, 20, 340, 300)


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
    assert meta["fundus_circle"] is None
    assert meta["crop_box"] == (0, 0, 30, 20)
    assert enhanced.size == transformed.size == fov.size == (32, 32)
    restored = restore_probability_map(torch.zeros((1, 32, 32)), meta)
    assert restored.shape == (1, 20, 30)
