"""Tests for the non-production annotation-resize diagnostic."""

import importlib.util
from pathlib import Path

import numpy as np


def _audit_module():
    path = Path(__file__).parents[1] / "scripts" / "audit_annotation_resizing.py"
    spec = importlib.util.spec_from_file_location("annotation_resize_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_area_any_preserves_tiny_component_lost_by_nearest_resize():
    audit = _audit_module()
    metadata = {"crop_box": (0, 0, 10, 10), "padding": (0, 0, 0, 0),
                "resized_size": (2, 2), "canvas_size": 2,
                "scale_x": 0.2, "scale_y": 0.2}
    source = np.zeros((10, 10), dtype=bool)
    source[1, 1] = True
    nearest = audit.transform_mask(source, metadata, "nearest")
    area_any = audit.transform_mask(source, metadata, "area_any")
    assert not nearest.any()
    assert area_any.any()
    nearest_metrics, nearest_missing = audit.evaluate_method(source, nearest, metadata, "nearest")
    area_metrics, area_missing = audit.evaluate_method(source, area_any, metadata, "area_any")
    assert nearest_metrics["potentially_removed_components"] == len(nearest_missing) == 1
    assert area_metrics["potentially_removed_components"] == len(area_missing) == 0
