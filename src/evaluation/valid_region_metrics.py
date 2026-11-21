"""Metrics restricted to an explicitly supplied valid image region."""

import torch

from src.evaluation.metrics import SegmentationMetricsAccumulator

METRIC_KEYS = (
    "dice",
    "iou",
    "precision",
    "sensitivity",
    "lesion_sensitivity",
    "false_positives_per_image",
    "empty_image_false_positives",
    "empty_images",
)


def _single_map(value, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2 or tensor.numel() == 0:
        raise ValueError(f"{name} must have shape [H,W] or [1,H,W]")
    return tensor


def _binary_map(value, name: str) -> torch.Tensor:
    tensor = _single_map(value, name)
    if tensor.is_complex() or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    if not torch.all((tensor == 0) | (tensor == 1)):
        raise ValueError(f"{name} must contain only binary 0/1 values")
    return tensor.bool()


def estimate_retinal_fov(
    image: torch.Tensor, intensity_threshold: int = 13
) -> torch.Tensor:
    """Apply the existing strict uint8 RGB max-channel FOV heuristic.

    RetinalDataset returns original RGB values as float32 CHW divided by 255.
    Rounding back to uint8 restores the scale on which the repository heuristic
    ``max(R, G, B) > 13`` is defined, including its strict boundary.
    """
    image = torch.as_tensor(image).detach().cpu()
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must have shape [3,H,W]")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("image must contain finite floating-point RGB values")
    if torch.any((image < 0) | (image > 1)):
        raise ValueError("image values must be normalized to [0,1]")
    if type(intensity_threshold) is not int or not 0 <= intensity_threshold <= 255:
        raise ValueError("intensity_threshold must be in [0,255]")
    rgb_uint8 = torch.round(image * 255).to(torch.uint8)
    return rgb_uint8.amax(dim=0) > intensity_threshold


def retinal_evaluation_region(image, valid_mask) -> tuple[torch.Tensor, torch.Tensor]:
    """Return estimated FOV and its intersection with validated padding validity."""
    fov = estimate_retinal_fov(image)
    valid = _binary_map(valid_mask, "valid_mask")
    if valid.shape != fov.shape:
        raise ValueError("valid_mask must match image dimensions exactly")
    return fov, fov & valid


class ValidRegionMetricsAccumulator:
    """Accumulate pixel and lesion metrics only inside a binary region mask."""

    def __init__(self, threshold: float = 0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        self.threshold = threshold
        self._metrics = SegmentationMetricsAccumulator(threshold=0.5)
        self.image_count = 0
        self.skipped_images = 0
        self.valid_pixels = 0
        self.total_pixels = 0
        self.excluded_ground_truth_pixels = 0
        self.total_ground_truth_pixels = 0
        self.excluded_predicted_pixels = 0

    def update(
        self,
        probability: torch.Tensor,
        target: torch.Tensor,
        region_mask: torch.Tensor,
    ) -> dict:
        """Mask thresholded prediction and ground truth without mutating inputs.

        Lesion components are recomputed after masking; a lesion crossing the
        region boundary is evaluated using only its in-region pixels.
        """
        probabilities = _single_map(probability, "probability")
        if not torch.isfinite(probabilities).all():
            raise ValueError("probability must contain only finite values")
        if torch.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("probability values must be in [0,1]")
        truth = _binary_map(target, "target")
        region = _binary_map(region_mask, "region_mask")
        if probabilities.shape != truth.shape or truth.shape != region.shape:
            raise ValueError("probability, target, and region_mask shapes must match")

        prediction = probabilities >= self.threshold
        total_ground_truth = int(truth.sum())
        excluded_ground_truth = int((truth & ~region).sum())
        excluded_prediction = int((prediction & ~region).sum())
        valid_pixels = int(region.sum())
        self.total_pixels += region.numel()
        self.valid_pixels += valid_pixels
        self.total_ground_truth_pixels += total_ground_truth
        self.excluded_ground_truth_pixels += excluded_ground_truth
        self.excluded_predicted_pixels += excluded_prediction
        self.skipped_images += int(valid_pixels == 0)

        record = {
            "available": valid_pixels > 0,
            "valid_pixels": valid_pixels,
            "total_pixels": region.numel(),
            "region_coverage": valid_pixels / region.numel(),
            "excluded_ground_truth_pixels": excluded_ground_truth,
            "excluded_ground_truth_pixel_percentage": (
                100 * excluded_ground_truth / total_ground_truth
                if total_ground_truth
                else None
            ),
            "excluded_predicted_pixels": excluded_prediction,
            "ground_truth_pixels": total_ground_truth,
            "predicted_pixels": int(prediction.sum()),
        }
        self.image_count += 1
        if valid_pixels == 0:
            record.update({key: None for key in METRIC_KEYS})
            record["skip_reason"] = "zero_valid_pixels"
            return record

        restricted_prediction = prediction & region
        restricted_truth = truth & region
        metric_record = self._metrics.update(
            restricted_prediction.to(torch.float32),
            restricted_truth.to(torch.float32),
        )
        record.update(metric_record)
        record.update(
            {
                "tp": int((restricted_prediction & restricted_truth).sum()),
                "fp": int((restricted_prediction & ~restricted_truth).sum()),
                "fn": int((~restricted_prediction & restricted_truth).sum()),
            }
        )
        return record

    def compute(self) -> dict:
        available = self._metrics.image_count > 0
        result = (
            self._metrics.compute() if available else {key: None for key in METRIC_KEYS}
        )
        result.update(
            {
                "available": available,
                "image_count": self.image_count,
                "evaluated_images": self._metrics.image_count,
                "skipped_images": self.skipped_images,
                "valid_pixels": self.valid_pixels,
                "total_pixels": self.total_pixels,
                "region_coverage": (
                    self.valid_pixels / self.total_pixels if self.total_pixels else None
                ),
                "excluded_ground_truth_pixels": self.excluded_ground_truth_pixels,
                "excluded_ground_truth_pixel_percentage": (
                    100
                    * self.excluded_ground_truth_pixels
                    / self.total_ground_truth_pixels
                    if self.total_ground_truth_pixels
                    else None
                ),
                "total_ground_truth_pixels": self.total_ground_truth_pixels,
                "excluded_predicted_pixels": self.excluded_predicted_pixels,
                "tp": self._metrics.tp if available else None,
                "fp": self._metrics.fp if available else None,
                "fn": self._metrics.fn if available else None,
            }
        )
        return result
