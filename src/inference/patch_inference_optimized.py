"""GPU-accumulating exhaustive Patch U-Net inference for validation."""

import torch

from src.data_processing.patches import extract_patch, generate_patch_coordinates


@torch.inference_mode()
def reconstruct_probability_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 16,
    device: str | torch.device | None = None,
    return_patches: bool = False,
):
    """Reconstruct a full probability map while keeping patch batches on device.

    Coordinates and prediction order match the reference implementation. The
    full input image and overlap accumulators stay on the model device; only
    the completed map is copied back to CPU.
    """
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must have shape [3,H,W]")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    coordinates = generate_patch_coordinates(
        tuple(image.shape[-2:]), patch_size, stride
    )
    target_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    image_device = image.to(target_device)
    height, width = image.shape[-2:]
    patch_sum = torch.zeros(
        (1, height, width), dtype=torch.float32, device=target_device
    )
    patch_count = torch.zeros_like(patch_sum)
    patch_predictions = [] if return_patches else None
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()

    try:
        for start in range(0, len(coordinates), batch_size):
            batch_coordinates = coordinates[start:start + batch_size]
            patches = torch.stack([
                extract_patch(image_device, coordinate, patch_size)
                for coordinate in batch_coordinates
            ])
            logits = model(patches)
            expected = (len(batch_coordinates), 1, patch_size, patch_size)
            if tuple(logits.shape) != expected:
                raise ValueError(
                    f"Model must return {expected}, got {tuple(logits.shape)}"
                )
            probabilities = torch.sigmoid(logits)
            for probability, (x, y) in zip(probabilities, batch_coordinates):
                region = (slice(y, y + patch_size), slice(x, x + patch_size))
                patch_sum[:, region[0], region[1]] += probability
                patch_count[:, region[0], region[1]] += 1
            if patch_predictions is not None:
                patch_predictions.append(probabilities)
    finally:
        for module, training in training_states:
            module.training = training

    probability_map = (patch_sum / patch_count.clamp_min(1)).cpu()
    if return_patches:
        return {
            "probability_map": probability_map,
            "patch_probabilities": torch.cat(patch_predictions).cpu(),
            "coordinates": coordinates,
        }
    return probability_map
