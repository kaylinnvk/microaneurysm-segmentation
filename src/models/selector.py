"""Lightweight MLP that predicts expected refinement benefit."""

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import torch
from src.numpy_checkpoint_compat import ensure_numpy_checkpoint_compat
from torch import nn


class BenefitMLP(nn.Module):
    """Small fully connected network for continuous benefit regression."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int] = (32, 16),
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive dimensions")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")

        widths = (input_size, *hidden_sizes)
        layers = []
        for input_width, output_width in pairwise(widths):
            layers.extend((
                nn.Linear(input_width, output_width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ))
        layers.append(nn.Linear(widths[-1], 1))
        self.network = nn.Sequential(*layers)

        self.config = {
            "input_size": int(input_size),
            "hidden_sizes": tuple(int(size) for size in hidden_sizes),
            "dropout": float(dropout),
        }

    def forward(
        self,
        features: torch.Tensor,
        check_finite: bool = True,
    ) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config["input_size"]:
            raise ValueError(
                f"Expected features [N,{self.config['input_size']}]"
            )
        if check_finite and not torch.isfinite(features).all().item():
            raise ValueError("Features must contain only finite values")
        return self.network(features).squeeze(-1)


class FeatureStandardizer:
    """Training-fitted mean and standard-deviation feature scaling."""

    def __init__(self):
        self.mean: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def fit(self, features: torch.Tensor) -> "FeatureStandardizer":
        features = torch.as_tensor(features).detach().float()
        if features.ndim != 2 or features.shape[0] < 2:
            raise ValueError("Training features must have shape [N,F], N>=2")
        if features.shape[1] == 0:
            raise ValueError("Training features must have at least one column")
        if not torch.isfinite(features).all().item():
            raise ValueError("Training features must contain only finite values")

        self.mean = features.mean(dim=0)
        self.scale = features.std(dim=0, unbiased=False).clamp_min(1e-8)
        return self

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        features = torch.as_tensor(features).detach().float()
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer must be fit before transform")
        if features.ndim != 2 or features.shape[1] != self.mean.numel():
            raise ValueError("Features have an unexpected shape")
        if not torch.isfinite(features).all().item():
            raise ValueError("Features must contain only finite values")
        standardized = (features - self.mean) / self.scale
        if not torch.isfinite(standardized).all().item():
            raise ValueError("Standardized features must contain only finite values")
        return standardized

    def state_dict(self) -> dict:
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer must be fit before saving")
        return {
            "mean": self.mean.detach().cpu(),
            "scale": self.scale.detach().cpu(),
        }

    def load_state_dict(self, state: dict) -> None:
        mean = torch.as_tensor(state["mean"], dtype=torch.float32)
        scale = torch.as_tensor(state["scale"], dtype=torch.float32)
        if mean.ndim != 1 or scale.shape != mean.shape:
            raise ValueError("Invalid feature scaler state")
        if torch.any(scale <= 0).item():
            raise ValueError("Feature scaler scales must be positive")
        self.mean = mean
        self.scale = scale


def save_selector_checkpoint(
    path: str | Path,
    model: BenefitMLP,
    scaler: FeatureStandardizer,
    feature_names: Sequence[str],
    config: dict,
    history: dict,
) -> None:
    """Save all artifacts required for reusable selector inference."""
    names = tuple(feature_names)
    if len(names) != model.config["input_size"]:
        raise ValueError("Feature names do not match model input size")
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "feature_names": names,
        "scaler": scaler.state_dict(),
        "config": config,
        "history": history,
    }, target)


def load_selector_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[BenefitMLP, FeatureStandardizer, dict]:
    """Load a selector model and return it with its fitted feature scaler."""
    ensure_numpy_checkpoint_compat()
    checkpoint = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=False,
    )
    model_config = checkpoint["model_config"]
    model = BenefitMLP(
        input_size=int(model_config["input_size"]),
        hidden_sizes=tuple(model_config["hidden_sizes"]),
        dropout=float(model_config["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    scaler = FeatureStandardizer()
    scaler.load_state_dict(checkpoint["scaler"])

    names = tuple(checkpoint["feature_names"])
    if len(names) != model.config["input_size"] or scaler.mean is None or scaler.mean.numel() != len(names):
        raise ValueError("Selector checkpoint feature schema does not match model or scaler")
    if len(set(names)) != len(names):
        raise ValueError("Selector checkpoint contains duplicate feature names")

    metadata = {
        "feature_names": names,
        "config": checkpoint["config"],
        "history": checkpoint["history"],
    }
    return model, scaler, metadata
