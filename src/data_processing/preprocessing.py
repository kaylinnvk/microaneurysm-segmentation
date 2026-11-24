"""Baseline and paper-based retinal image preprocessing utilities.

``paper_preprocess`` implements Atada et al. (2026), Data preprocessing.
Conventions not specified by the paper are documented in its implementation.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


def resize_and_pad(image: Image.Image, mask: Image.Image, target_size=(1024, 1024)):
    """Baseline aspect-ratio resize and symmetric black padding."""
    if image.size != mask.size:
        raise ValueError("Image and mask dimensions must match.")
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError("Target dimensions must be positive.")
    ow, oh = image.size
    scale = min(target_w / ow, target_h / oh)
    nw, nh = min(target_w, max(1, round(ow * scale))), min(target_h, max(1, round(oh * scale)))
    image, mask = image.resize((nw, nh), Image.Resampling.BILINEAR), mask.resize((nw, nh), Image.Resampling.NEAREST)
    left, top = (target_w - nw) // 2, (target_h - nh) // 2
    right, bottom = target_w - nw - left, target_h - nh - top
    pad = (left, top, right, bottom)
    valid = ImageOps.expand(Image.new("L", (nw, nh), 1), border=pad, fill=0)
    return ImageOps.expand(image, border=pad, fill=0), ImageOps.expand(mask, border=pad, fill=0), valid, {
        "original_size": (oh, ow), "resized_size": (nh, nw), "scale_x": nw / ow,
        "scale_y": nh / oh, "padding": (top, left, bottom, right)}


def _largest_circle(rgb):
    # Paper equation: I'=(255/phi)*(I/(255/theta))**2, phi=1.3, theta=1.5.
    transformed = (255 / 1.3) * (rgb.astype(np.float32) / (255 / 1.5)) ** 2
    gray = cv2.cvtColor(np.clip(transformed, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea, default=None)
    if largest is None or cv2.contourArea(largest) <= 0:
        return None
    (x, y), radius = cv2.minEnclosingCircle(largest)
    return (x, y, radius) if radius > 100 else None


def _profile_circle(rgb):
    """Paper's red-column-profile fallback. Threshold 10 is an explicit assumption."""
    cols = np.flatnonzero(rgb[..., 0].mean(axis=0) > 10)
    if cols.size < 2:
        return None
    left, right = int(cols[0]), int(cols[-1])
    radius = (right - left + 1) / 2
    return ((left + right) / 2, rgb.shape[0] / 2, radius) if radius >= 120 else None


def _crop(rgb, ma, circle):
    h, w = rgb.shape[:2]
    if circle is None:
        return rgb, ma, (0, 0, w, h), None
    cx, cy, radius = circle
    side = max(1, int(round(2 * radius)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return rgb, ma, (0, 0, w, h), None
    return rgb[y0:y1, x0:x1], ma[y0:y1, x0:x1], (x0, y0, x1, y1), circle


def _resize_pad(rgb, ma, canvas):
    h, w = rgb.shape[:2]
    scale = min(canvas / w, canvas / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    ma = cv2.resize(ma, (nw, nh), interpolation=cv2.INTER_NEAREST)
    left, top = (canvas - nw) // 2, (canvas - nh) // 2
    out_rgb, out_ma = np.zeros((canvas, canvas, 3), np.uint8), np.zeros((canvas, canvas), np.uint8)
    out_rgb[top:top + nh, left:left + nw], out_ma[top:top + nh, left:left + nw] = rgb, ma
    return out_rgb, out_ma, (top, left, canvas - nh - top, canvas - nw - left), (nh, nw)


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return ((x * x + y * y) <= radius * radius).astype(np.uint8)


def paper_preprocess(image: Image.Image, mask: Image.Image, canvas_size=768):
    """Five-stage paper pipeline; returns enhanced RGB, binary MA/FOV masks, metadata."""
    if image.size != mask.size:
        raise ValueError("Image and mask dimensions must match.")
    if canvas_size <= 0:
        raise ValueError("canvas_size must be positive")
    rgb = np.asarray(image.convert("RGB"))
    ma = (np.asarray(mask) > 0).astype(np.uint8) * 255
    circle = _largest_circle(rgb) or _profile_circle(rgb)
    cropped, cropped_ma, crop_box, accepted = _crop(rgb, ma, circle)
    standardized, transformed_ma, padding, resized_size = _resize_pad(cropped, cropped_ma, canvas_size)
    gray = cv2.cvtColor(standardized, cv2.COLOR_RGB2GRAY)
    binary = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 10, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fundus = np.zeros_like(binary)
    cv2.drawContours(fundus, contours, -1, 255, cv2.FILLED)
    eroded = cv2.erode(fundus, _disk(5), iterations=1)
    zoom_size = max(canvas_size + 1, round(canvas_size * 1.15))
    zoomed = cv2.resize(standardized, (zoom_size, zoom_size), interpolation=cv2.INTER_CUBIC)
    delta = (zoom_size - canvas_size) // 2
    zoomed = zoomed[delta:delta + canvas_size, delta:delta + canvas_size]
    composed = np.where((eroded > 0)[..., None], standardized, zoomed).astype(np.float32)
    residual = composed - cv2.GaussianBlur(composed, (0, 0), 10, 10)
    std = float(residual.std())
    if std > np.finfo(np.float32).eps:
        residual /= std
    lo, hi = float(residual.min()), float(residual.max())
    enhanced = np.zeros_like(residual) if hi <= lo else (residual - lo) / (hi - lo)
    enhanced[eroded == 0] = 0
    x0, y0, x1, y1 = crop_box
    metadata = {"original_size": (rgb.shape[0], rgb.shape[1]), "crop_box": crop_box,
                "crop_size": (y1-y0, x1-x0), "resized_size": resized_size,
                "scale_x": resized_size[1] / (x1-x0), "scale_y": resized_size[0] / (y1-y0),
                "padding": padding, "canvas_size": canvas_size, "fundus_circle": accepted,
                "detection_failed": accepted is None, "preprocessing": "paper"}
    return Image.fromarray(np.round(enhanced * 255).astype(np.uint8)), Image.fromarray((transformed_ma > 0).astype(np.uint8) * 255), Image.fromarray((fundus > 0).astype(np.uint8)), metadata
