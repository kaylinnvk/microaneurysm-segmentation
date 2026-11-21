"""Read-only verification for resuming optimized Patch U-Net training."""

import argparse
import math
from pathlib import Path
from pprint import pprint

import torch


class PreflightError(ValueError):
    """Raised when a resume checkpoint cannot safely continue this experiment."""


CRITICAL_SETTINGS = (
    "seed", "epochs", "batch_size", "learning_rate", "weight_decay",
    "patch_size", "stride", "patches_per_image", "positive_fraction",
    "bce_weight", "dice_weight", "positive_weight", "threshold",
    "patch_validation_samples", "full_validation_every", "channels",
    "norm_groups",
)
REQUIRED_RNG_KEYS = ("python", "numpy", "torch_cpu", "dataloader_generator")


def baseline_expected_config(epochs: int = 50, patch_validation_every: int = 1) -> dict:
    """Experiment values used by the current baseline Patch U-Net run."""
    return {
        "seed": 42, "epochs": epochs, "batch_size": 8,
        "learning_rate": 1e-4, "weight_decay": 1e-4,
        "patch_size": 256, "stride": 128, "patches_per_image": 32,
        "positive_fraction": 0.5, "bce_weight": 1.0, "dice_weight": 1.0,
        "positive_weight": 1.0, "threshold": 0.5,
        "patch_validation_samples": 8192,
        "patch_validation_every": patch_validation_every,
        "full_validation_every": 5, "channels": [16, 32, 64, 128],
        "norm_groups": 8,
    }


def baseline_model_config() -> dict:
    return {
        "in_channels": 3, "out_channels": 1,
        "channels": (16, 32, 64, 128), "norm_groups": 8,
    }


def _plain(value):
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def inspect_checkpoint(
    checkpoint_path: str | Path,
    best_checkpoint_path: str | Path,
    expected_config: dict,
    expected_model_config: dict,
    device: str = "cuda",
    allow_missing_rng: bool = False,
) -> dict:
    """Validate architecture, experiment settings, optimizer, RNG and best state."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    errors = []
    warnings = []
    if "model_state_dict" not in checkpoint:
        errors.append("checkpoint has no model_state_dict")
    epoch = checkpoint.get("epoch")
    if not isinstance(epoch, int) or epoch < 0:
        errors.append(f"invalid checkpoint epoch: {epoch!r}")
        next_epoch = None
    else:
        next_epoch = epoch + 1
        if next_epoch > expected_config["epochs"]:
            errors.append(
                f"checkpoint epoch {epoch} is already at/after target "
                f"{expected_config['epochs']}"
            )

    saved_model_config = checkpoint.get("model_config")
    if _plain(saved_model_config) != _plain(expected_model_config):
        errors.append(
            f"model architecture mismatch: saved={saved_model_config!r}, "
            f"requested={expected_model_config!r}"
        )

    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, dict):
        errors.append("checkpoint has no readable experiment config")
        saved_config = {}
    for key in CRITICAL_SETTINGS:
        if key not in saved_config:
            errors.append(f"checkpoint config is missing required setting {key!r}")
        elif _plain(saved_config[key]) != _plain(expected_config[key]):
            errors.append(
                f"experiment setting {key!r} mismatch: "
                f"saved={saved_config[key]!r}, requested={expected_config[key]!r}"
            )

    optimizer = checkpoint.get("optimizer_state_dict")
    effective_lrs = []
    if not isinstance(optimizer, dict) or not optimizer.get("param_groups"):
        errors.append("checkpoint has no optimizer parameter groups")
    else:
        groups = optimizer["param_groups"]
        effective_lrs = [float(group["lr"]) for group in groups]
        for index, group in enumerate(groups):
            if not math.isclose(
                float(group["lr"]), expected_config["learning_rate"],
                rel_tol=0, abs_tol=1e-12,
            ):
                errors.append(
                    f"optimizer group {index} learning rate is {group['lr']}, "
                    f"expected {expected_config['learning_rate']}"
                )
            if not math.isclose(
                float(group.get("weight_decay", 0)), expected_config["weight_decay"],
                rel_tol=0, abs_tol=1e-12,
            ):
                errors.append(f"optimizer group {index} weight_decay mismatch")
            if "betas" not in group:
                errors.append(f"optimizer group {index} is not AdamW-compatible")
            elif tuple(group["betas"]) != (0.9, 0.999):
                errors.append(f"optimizer group {index} AdamW betas mismatch")
            if not math.isclose(float(group.get("eps", 0)), 1e-8, rel_tol=0, abs_tol=1e-15):
                errors.append(f"optimizer group {index} AdamW epsilon mismatch")
            if group.get("amsgrad", False):
                errors.append(f"optimizer group {index} unexpectedly enables AMSGrad")
        if not optimizer.get("state"):
            warnings.append("optimizer state is empty; verify this is an epoch checkpoint")

    rng_state = checkpoint.get("rng_state")
    rng_keys = sorted(rng_state) if isinstance(rng_state, dict) else []
    missing_rng = [key for key in REQUIRED_RNG_KEYS if key not in rng_keys]
    if device.startswith("cuda") and "torch_cuda" not in rng_keys:
        missing_rng.append("torch_cuda")
    if missing_rng:
        message = "RNG state is missing: " + ", ".join(missing_rng)
        if allow_missing_rng:
            warnings.append(message + " (explicitly allowed; exact RNG continuation unavailable)")
        else:
            errors.append(message + "; pass --allow-missing-rng only if acceptable")

    best_checkpoint = torch.load(
        best_checkpoint_path, map_location="cpu", weights_only=False
    )
    best_metrics = best_checkpoint.get("metrics", {})
    best_score = best_metrics.get("dice") if isinstance(best_metrics, dict) else None
    recorded_best = checkpoint.get("best_full_image_dice")
    if best_score is None or recorded_best is None:
        errors.append("latest/best checkpoint is missing full-image best Dice metadata")
    elif not math.isclose(float(best_score), float(recorded_best), rel_tol=0, abs_tol=1e-12):
        errors.append(
            f"best checkpoint Dice {best_score} disagrees with latest metadata "
            f"{recorded_best}"
        )
    if _plain(best_checkpoint.get("model_config")) != _plain(expected_model_config):
        errors.append("best checkpoint architecture does not match requested architecture")

    saved_patch_frequency = saved_config.get("patch_validation_every", 1)
    approved_change = None
    if saved_patch_frequency != expected_config["patch_validation_every"]:
        approved_change = {
            "from": saved_patch_frequency,
            "to": expected_config["patch_validation_every"],
            "reason": "patch-validation logging cadence only; full-image selection is unchanged",
        }

    report = {
        "checkpoint": str(checkpoint_path),
        "best_checkpoint": str(best_checkpoint_path),
        "epoch": epoch,
        "next_epoch": next_epoch,
        "target_epochs": expected_config["epochs"],
        "model_config": saved_model_config,
        "effective_learning_rates": effective_lrs,
        "rng_keys": rng_keys,
        "patch_validation_frequency_change": approved_change,
        "best_full_image_dice": recorded_best,
        "warnings": warnings,
        "errors": errors,
    }
    if errors:
        raise PreflightError("Resume preflight failed:\n- " + "\n- ".join(errors))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--best-checkpoint", required=True)
    parser.add_argument("--allow-missing-rng", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patch-validation-every", type=int, default=5)
    args = parser.parse_args()
    config = baseline_expected_config(args.epochs, args.patch_validation_every)
    model_config = baseline_model_config()
    source = Path(args.resume).resolve()
    best = Path(args.best_checkpoint).resolve()
    output = Path(args.output_dir).resolve()
    if output in {source.parent, best.parent}:
        parser.error("output-dir must be separate to protect the supplied checkpoints")
    if (output / "latest.pt").exists() or (output / "best.pt").exists():
        parser.error("output-dir already contains checkpoints; choose a new run directory")
    report = inspect_checkpoint(
        source, best, config, model_config, args.device, args.allow_missing_rng
    )
    pprint(report, sort_dicts=False)


if __name__ == "__main__":
    main()
