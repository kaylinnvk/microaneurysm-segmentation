"""Patch U-Net checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch

from src.models.patch_unet import PatchUNet


VALID_PREPROCESSING = frozenset({"baseline", "paper"})


def checkpoint_preprocessing(checkpoint: dict) -> str:
    """Return a checkpoint's Patch U-Net input preprocessing contract.

    Checkpoints created before preprocessing was recorded are baseline
    checkpoints.  This preserves their existing inference behavior.
    """
    config = checkpoint.get("config") or {}
    preprocessing = config.get("preprocessing", "baseline")
    if preprocessing not in VALID_PREPROCESSING:
        raise ValueError(
            "Checkpoint preprocessing must be 'baseline' or 'paper'; "
            f"got {preprocessing!r}"
        )
    return preprocessing


def checkpoint_evaluation_settings(checkpoint: dict) -> dict:
    """Read the saved Patch U-Net input/evaluation contract.

    Legacy checkpoints predate these fields and are interpreted using the
    historic baseline defaults.  Callers must use this contract rather than
    silently applying current CLI defaults to a checkpoint.
    """
    config = checkpoint.get("config") or {}
    settings = {
        "preprocessing": checkpoint_preprocessing(checkpoint),
        "patch_size": config.get("patch_size", 256),
        "stride": config.get("stride", 128),
        "threshold": config.get("threshold", 0.5),
    }
    if (not isinstance(settings["patch_size"], int)
            or not isinstance(settings["stride"], int)
            or settings["patch_size"] <= 0
            or not 0 < settings["stride"] <= settings["patch_size"]):
        raise ValueError("Checkpoint patch size and stride are invalid")
    if not isinstance(settings["threshold"], (int, float)) or not 0 <= settings["threshold"] <= 1:
        raise ValueError("Checkpoint threshold must be between 0 and 1")
    settings["threshold"] = float(settings["threshold"])
    return settings


def _rng_state(generator: torch.Generator | None = None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator": generator.get_state() if generator is not None else None,
    }
    return state


def _restore_rng_state(state: dict, generator: torch.Generator | None = None) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    if generator is not None and state.get("dataloader_generator") is not None:
        generator.set_state(state["dataloader_generator"].cpu())


def save_checkpoint(path: str | Path, model: PatchUNet,
                    optimizer: torch.optim.Optimizer | None, epoch: int,
                    config: dict, metrics: dict,
                    best_full_image_dice: float | None = None,
                    generator: torch.Generator | None = None,
                    scaler=None) -> None:
    """Save a resumable checkpoint (optimizer may be absent for inference)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
                "epoch": int(epoch), "model_config": model.config,
                "config": config, "metrics": metrics,
                "best_full_image_dice": best_full_image_dice,
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "rng_state": _rng_state(generator)}, target)


def load_checkpoint(path: str | Path, model: PatchUNet,
                    optimizer: torch.optim.Optimizer | None = None,
                    map_location: str | torch.device = "cpu",
                    generator: torch.Generator | None = None,
                    restore_rng: bool = True,
                    expected_preprocessing: str | None = None,
                    scaler=None) -> dict:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    preprocessing = checkpoint_preprocessing(checkpoint)
    if (
        expected_preprocessing is not None
        and preprocessing != expected_preprocessing
    ):
        raise ValueError(
            "Checkpoint preprocessing mismatch: "
            f"checkpoint={preprocessing!r}, requested={expected_preprocessing!r}"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if restore_rng and checkpoint.get("rng_state") is not None:
        _restore_rng_state(checkpoint["rng_state"], generator)
    return checkpoint
